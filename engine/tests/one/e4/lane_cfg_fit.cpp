// engine/tests/one/e4/lane_cfg_fit.cpp - case F of LANE-CFG.sh (row DS-009). ASD-STE100.
// FIT_CUT is the text of the DeepSeek members under test (cut from ds4_model.cu); FIT_CALL is the expression that gives the answer.
// OLD build: FIT_CUT = cpu_lane_fits_ram of the parent. NEW build: FIT_CUT = struct LaneFitPort of the tree, FIT_CALL = the core rule.
// Both are run over the same random states with the same stubs; each stub prints one token when the member is called. The outputs must be equal.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#ifdef FIT_NEW
#include "one_lane.hpp"
#endif

#include FIT_COPY_RULE   // the file with copy_all_fits (the parent's ds4_experts_rule.hpp cut), or nothing in the tree build

static const char* g_host[2] = {nullptr, nullptr};   // the host text of STRATA_ONE_HOST_TIER_GB and _ALL
static const char* one_host_text(const char* one, const char*) {
    std::printf(" text=%s", one);
    return std::strstr(one, "_ALL") != nullptr ? g_host[1] : g_host[0];
}
struct Dev { bool charged = false; };
struct Pk { bool gguf = true; };
struct Opt { int mmap_experts = -1; double ssd_cache_gb = -1.0; };
static uint64_t g_avail = 0;
static double g_exp = 0, g_share = 0, g_room = 1e300;
static uint64_t ram_avail() { std::printf(" avail"); return g_avail; }
// U-ADAPT-DS4: the tree text of margin() reads the row pair.store.floor_mib (8192 MiB on this PC) through ds4_one_rows; this stub gives the same 8 GiB. The parent text uses kRamMargin.
namespace ds4_one_rows { inline uint64_t ram_margin_bytes() { return 8ull << 30; } }
struct Impl {
    static constexpr uint64_t kRamMargin = 8ull << 30;
    Pk pk;
    Opt o;
    std::vector<Dev> devs;
    bool commit_charged(const Dev& d) const { std::printf(" charged"); return d.charged; }
    double commit_room() const { std::printf(" room"); return g_room; }
    double gpu_expert_share(double* exp_out = nullptr, double* room_out = nullptr, double* other_out = nullptr) const {
        std::printf(" share");
        if (exp_out) *exp_out = g_exp;
        if (room_out) *room_out = 0;
        if (other_out) *other_out = 0;
        return g_share;
    }
#include "fit_cut.inc"
    bool answer() const { return FIT_CALL; }
};
int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    uint64_t x = 0x9e3779b97f4a7c15ull;
    auto rnd = [&](uint64_t n) { x ^= x << 13; x ^= x >> 7; x ^= x << 17; return x % n; };
    const char* texts[] = {nullptr, "0", "1", "x", "2"};
    for (int it = 0; it < 20000; ++it) {
        Impl I;
        I.pk.gguf = rnd(5) != 0;
        I.o.mmap_experts = (int) rnd(3) - 1;
        I.o.ssd_cache_gb = rnd(3) == 0 ? 5.0 : (rnd(2) ? -1.0 : 0.0);
        const int nd = (int) rnd(4);
        for (int d = 0; d < nd; ++d) { Dev v; v.charged = rnd(6) == 0; I.devs.push_back(v); }
        g_host[0] = rnd(6) == 0 ? "12" : nullptr;
        g_host[1] = texts[rnd(5)];
        g_avail = rnd(4) == 0 ? ~uint64_t{0} : rnd(300) * (1ull << 30);
        g_exp = rnd(5) == 0 ? 0.0 : (double) rnd(200) * 1e9;
        g_share = (double) rnd(16) / 8.0 - 0.1;
        g_room = rnd(3) == 0 ? (double) rnd(300) * 1e9 : 1e300;
        if (rnd(7) == 0) setenv("DS4_STORE_GB", "30", 1); else unsetenv("DS4_STORE_GB");
        std::printf("it=%d", it);
        const bool a = I.answer();
        std::printf(" => %d\n", (int) a);
    }
    return 0;
}
