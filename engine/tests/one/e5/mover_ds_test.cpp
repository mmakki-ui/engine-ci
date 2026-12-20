// mover_ds_test.cpp - unit MOVER-DS: behavioral identity of ds4_one_pool (base 7236b851 vs core mover/pool) and Elastic lifecycle tests.
#include "old_pool.hpp"
#include "dsv41/ds4_one_pool.hpp"
#include "one/core/one_mover.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

// Fake CUDA virtual memory driver; VmmPool and ExpertHeat are the real core classes.
namespace strata::core {
static uint64_t g_gran = 1024;
static unsigned long long g_next = 0;
static long g_freed = 0;
static bool g_vmm_ok = true;
static uint64_t g_fail_chunk_at = 0;  // 0 = never fail; > 0 = vmm_chunk_new returns 0 when g_next + 1 == g_fail_chunk_at
bool vmm_available() { return g_vmm_ok; }
uint64_t vmm_granularity() { return g_gran; }
VmmChunk vmm_chunk_new() {
    if (g_fail_chunk_at > 0 && g_next + 1 >= g_fail_chunk_at) return 0;
    return ++g_next;
}
void vmm_chunk_free(VmmChunk) { ++g_freed; }
bool VmmRange::reserve(uint64_t bytes) {
    if (g_gran == 0 || bytes == 0) return false;
    h_.assign(static_cast<size_t>((bytes + g_gran - 1) / g_gran), 0);
    base_ = 0x200000;
    return true;
}
void VmmRange::release() {
    for (auto& h : h_) {
        if (h != 0) { ++g_freed; h = 0; }
    }
    h_.clear();
    base_ = 0;
}
int64_t VmmRange::mapped_count() const {
    int64_t n = 0;
    for (auto h : h_) n += (h != 0);
    return n;
}
VmmChunk VmmRange::unmap(int64_t i) {
    if (!mapped(i)) return 0;
    const VmmChunk h = h_[static_cast<size_t>(i)];
    h_[static_cast<size_t>(i)] = 0;
    return h;
}
bool VmmRange::map_one(int64_t i, VmmChunk h) { h_[static_cast<size_t>(i)] = h; return true; }
bool VmmRange::set_access(int64_t, int64_t) { return true; }
bool VmmRange::commit_run(int64_t, int64_t) { return true; }
}  // namespace strata::core

namespace O = ds4_one_pool_base;
namespace N = ds4_one_pool;

struct OldNs {
    using LayerPlan = O::LayerPlan;
    using Elastic = O::Elastic;
    using Dims = O::Dims;
    using Hooks = O::Hooks;
    static O::Layout plan_layout(std::vector<LayerPlan> p, uint64_t a) { return O::plan_layout(std::move(p), a); }
    static std::vector<strata::one::PoolSlot> pool_slots(const O::Layout& L) { return O::pool_slots(L); }
    static bool init_pool(strata::one::VmmPool& pool, const Dims& d, const std::vector<strata::one::PoolSlot>& s,
                          uint64_t tot, uint64_t init_b, unsigned long long min_b, const float* pr) {
        return O::init_pool(pool, d, s, tot, init_b, min_b, pr);
    }
    static void feed_routing(strata::one::VmmPool& pool, const int32_t* k, int c, int m) { O::feed_routing(pool, k, c, m); }
};

struct NewNs {
    using LayerPlan = N::LayerPlan;
    using Elastic = N::Elastic;
    using Dims = N::Dims;
    using Hooks = N::Hooks;
    static N::Layout plan_layout(std::vector<LayerPlan> p, uint64_t a) { return N::plan_layout(std::move(p), a); }
    static std::vector<strata::one::PoolSlot> pool_slots(const N::Layout& L) { return N::pool_slots(L); }
    static bool init_pool(strata::one::VmmPool& pool, const Dims& d, const std::vector<strata::one::PoolSlot>& s,
                          uint64_t tot, uint64_t init_b, unsigned long long min_b, const float* pr) {
        return N::init_pool(pool, d, s, tot, init_b, min_b, pr);
    }
    static void feed_routing(strata::one::VmmPool& pool, const int32_t* k, int c, int m) { N::feed_routing(pool, k, c, m); }
};

static long g_checks = 0, g_fail = 0;
#define CHK(cond, ...)                                                                         \
    do {                                                                                       \
        ++g_checks;                                                                            \
        if (!(cond)) {                                                                         \
            ++g_fail;                                                                          \
            if (g_fail <= 20) {                                                                \
                std::printf("  FAIL line %d: ", __LINE__);                                     \
                std::printf(__VA_ARGS__);                                                      \
                std::printf("\n");                                                             \
            }                                                                                  \
        }                                                                                      \
    } while (0)

static std::string fmt_keys(const std::vector<int>& v) {
    std::ostringstream o;
    o << "[";
    for (int k : v) o << k << " ";
    o << "]";
    return o.str();
}

static std::string fmt_pairs(const std::vector<std::pair<int, uint64_t>>& v) {
    std::ostringstream o;
    o << "[";
    for (const auto& p : v) o << p.first << ":" << p.second << " ";
    o << "]";
    return o.str();
}

template <class NS>
static std::string run_elastic_scenario(bool use_prior, int swap_mode, uint64_t min_keep_chunks, int reload_fail_mod, bool extra_kv_fail) {
    // swap_mode: 0 = null d2d_swap (new HookBridge sets nullptr), 1 = d2d_swap returns false, 2 = d2d_swap returns true when key%2==1
    strata::core::g_gran = 1024;
    strata::core::g_next = 0;
    strata::core::g_freed = 0;
    strata::core::g_vmm_ok = true;
    strata::core::g_fail_chunk_at = 0;

    std::ostringstream log;
    std::vector<typename NS::LayerPlan> plans;
    const int n_exp = 8;
    const int n_layers = 3;
    const int n_slots_arr[3] = {6, 4, 5};
    const uint64_t units[3] = {512, 768, 512};
    for (int li = 0; li < n_layers; ++li) {
        typename NS::LayerPlan p;
        p.layer = li;
        p.n_exp = n_exp;
        p.n_slots = n_slots_arr[li];
        p.unit = units[li];
        for (int s = 0; s < p.n_slots; ++s) p.order.push_back((s * 3 + li) % n_exp);
        plans.push_back(std::move(p));
    }

    typename NS::Elastic el;
    el.lay = NS::plan_layout(std::move(plans), 256);
    el.max_context = 16384;
    el.start_tokens = 1024;
    el.step_tokens = 1024;
    el.zero = [&log](uint8_t* ptr, uint64_t bytes) {
        log << "zero " << (ptr != nullptr ? 1 : 0) << " " << bytes << "\n";
    };

    const uint64_t total = el.lay.total;
    const uint64_t init_b = el.lay.init_bytes;
    const unsigned long long floor_b = min_keep_chunks * strata::core::g_gran;
    typename NS::Dims dm;
    dm.n_layers = n_layers;
    dm.n_experts = n_exp;
    dm.top_k = 2;

    std::vector<float> prior((size_t) n_layers * (size_t) n_exp, 0.5f);
    for (size_t i = 0; i < prior.size(); ++i) prior[i] = 0.2f + 0.05f * static_cast<float>((i * 5) % 11);

    const bool ok_init = NS::init_pool(el.pool, dm, NS::pool_slots(el.lay), total, init_b, floor_b, use_prior ? prior.data() : nullptr);
    log << "init=" << ok_init << " mapped=" << el.pool.mapped_chunks() << " res=" << el.pool.resident_count() << "\n";
    el.state_init();

    // Add 2 KV arrays (compressed KV ratio 1, index keys ratio 2)
    uint8_t* b0 = el.kv_add(1, 4, 16384);
    uint8_t* b1 = el.kv_add(2, 4, 16384);
    log << "kv_add=" << (b0 != nullptr) << "," << (b1 != nullptr) << " kv_bytes=" << el.kv_mapped_bytes() << "\n";

    // Feed routing (include batch_m >= 16 prefill skip and decode steps)
    std::mt19937 rng(42);
    for (int step = 0; step < 180; ++step) {
        int32_t keys[6];
        for (int i = 0; i < 6; ++i) keys[i] = static_cast<int32_t>(rng() % (n_layers * n_exp));
        const int bm = (step % 15 == 0) ? 16 : (step % 3 + 1);
        NS::feed_routing(el.pool, keys, 6, bm);
    }

    typename NS::Hooks h;
    h.sync = [&log] { log << "sync\n"; };
    if (swap_mode == 1) {
        h.d2d_swap = [&log](uint64_t a, uint64_t b, uint32_t bytes) {
            log << "swap " << a << " " << b << " " << bytes << " 0\n";
            return false;
        };
    } else if (swap_mode == 2) {
        h.d2d_swap = [&log](uint64_t a, uint64_t b, uint32_t bytes) {
            const bool ok = ((a + b) / 256) % 2 == 1;
            log << "swap " << a << " " << b << " " << bytes << " " << (ok ? 1 : 0) << "\n";
            return ok;
        };
    }
    h.publish = [&log, &el](const std::vector<int>& ev, const std::vector<std::pair<int, uint64_t>>& mv) {
        log << "publish " << fmt_keys(ev) << " " << fmt_pairs(mv) << "\n";
        const auto refs = el.on_evict(ev);
        log << "evict_refs=" << refs.size();
        for (int cs : el.cur_slots) log << "," << cs;
        log << "\n";
    };
    h.h2d_reload = [&log, reload_fail_mod](int key, uint64_t off, uint32_t bytes) {
        const bool ok = reload_fail_mod <= 0 || (key % reload_fail_mod != 0);
        log << "reload " << key << " " << off << " " << bytes << " " << (ok ? 1 : 0) << "\n";
        return ok;
    };
    h.restore_publish = [&log, &el](const std::vector<std::pair<int, uint64_t>>& rs) {
        log << "restore " << fmt_pairs(rs) << "\n";
        const auto refs = el.on_restore(rs);
        log << "restore_refs=" << refs.size();
        for (const auto& r : refs) log << "(" << r.plan << ":" << r.expert << ":" << r.slot << ":" << r.demote << ")";
        for (int cs : el.cur_slots) log << "," << cs;
        log << "\n";
    };

    // Call give_back before any growth (nothing to free)
    log << "early_back=" << el.give_back(h) << "\n";

    // Grow steps: already covered, free-room-covers, pool-evicts, larger grow, optional OOM
    const int64_t targets[] = {1024, 2048, 4096, 8192, 14336};
    const unsigned long long avails[] = {8192, 65536, 0, 2048, 0};
    for (int i = 0; i < 5; ++i) {
        if (extra_kv_fail && i == 4) strata::core::g_fail_chunk_at = strata::core::g_next + 2;
        const bool ok = el.ensure(targets[i], avails[i], 2048, h);
        log << "ensure[" << i << "]=" << ok << " mapped=" << el.pool.mapped_chunks() << " res=" << el.pool.resident_count()
            << " donated=" << el.pool.donated_chunk_count() << " kv_bytes=" << el.kv_mapped_bytes()
            << " to_kv=" << el.chunks_to_kv << " grows=" << el.grows << "\n";
    }
    strata::core::g_fail_chunk_at = 0;

    // Return chunks to pool
    const int64_t back = el.give_back(h);
    log << "give_back=" << back << " mapped=" << el.pool.mapped_chunks() << " res=" << el.pool.resident_count()
        << " donated=" << el.pool.donated_chunk_count() << " kv_bytes=" << el.kv_mapped_bytes()
        << " back=" << el.chunks_back << " returns=" << el.returns << "\n";

    char hbuf[64];
    for (int k = 0; k < n_layers * n_exp; ++k) {
        std::snprintf(hbuf, sizeof(hbuf), "%.8g ", static_cast<double>(el.pool.heat().score(k)));
        log << hbuf;
    }
    log << "\nfreed=" << strata::core::g_freed << "\n";
    return log.str();
}

static void test_helpers_identity() {
    std::mt19937 rng(99);
    for (int i = 0; i < 200; ++i) {
        const int nl = 1 + static_cast<int>(rng() % 32);
        const int ne = static_cast<int>(rng() % 64);
        const int tk = static_cast<int>(rng() % 9);
        const auto ho = O::heat_layout(O::Dims{nl, ne, tk});
        const auto hn = N::heat_layout(N::Dims{nl, ne, tk});
        CHK(ho.n_phys == hn.n_phys && ho.n_experts == hn.n_experts && ho.core_start == hn.core_start && ho.core_end == hn.core_end &&
            ho.loop_mult == hn.loop_mult && ho.prior_pick_rate == hn.prior_pick_rate && ho.picks_per_token == hn.picks_per_token,
            "heat_layout mismatch %d", i);
    }

    for (int i = 0; i < 200; ++i) {
        O::KvShape ko;
        N::KvShape kn;
        ko.fixed_bytes = kn.fixed_bytes = static_cast<uint64_t>(rng() % 4096);
        const int ns = static_cast<int>(rng() % 5);
        for (int s = 0; s < ns; ++s) {
            const int64_t ratio = static_cast<int64_t>(rng() % 5) - 1;  // includes -1, 0, 1, 2, 3
            const uint64_t rb = 64 + static_cast<uint64_t>(rng() % 1024);
            ko.streams.push_back(O::KvStream{ratio, rb});
            kn.streams.push_back(N::KvStream{ratio, rb});
        }
        const int64_t toks[] = {-10, -1, 0, 1, 3, 127, 4096, 100000};
        for (int64_t t : toks) {
            CHK(O::kv_bytes(ko, t) == N::kv_bytes(kn, t), "kv_bytes mismatch i=%d t=%lld", i, (long long) t);
        }
        const uint64_t b = static_cast<uint64_t>(rng()) * 17ULL;
        const uint64_t g = (i % 10 == 0) ? 0ULL : (1ULL << (rng() % 22));
        CHK(O::chunks_for(b, g) == N::chunks_for(b, g), "chunks_for mismatch b=%llu g=%llu", (unsigned long long) b, (unsigned long long) g);
    }

    const std::vector<int> order = {5, 1, 9, 3, 7, 0, 2, 8};
    auto body = [](int k) { return static_cast<uint32_t>(300 + k * 37); };
    auto gu = [](int k) { return k % 4; };
    auto dn = [](int k) { return (k + 1) % 5; };
    for (uint64_t align : {0ULL, 1ULL, 64ULL, 256ULL}) {
        const auto so = O::make_slots(order, body, gu, dn, align);
        const auto sn = N::make_slots(order, body, gu, dn, align);
        CHK(so.size() == sn.size(), "make_slots size");
        for (size_t i = 0; i < so.size(); ++i) {
            CHK(so[i].key == sn[i].key && so[i].body_off == sn[i].body_off && so[i].body_bytes == sn[i].body_bytes &&
                so[i].gu_code == sn[i].gu_code && so[i].dn_code == sn[i].dn_code && so[i].resident == sn[i].resident,
                "make_slots[%zu] mismatch align=%llu", i, (unsigned long long) align);
        }
    }
}

static void test_start_controls() {
    unsetenv("STRATA_ONE_PLACE_POOL");
    unsetenv("STRATA_ONE_PLACE_POOL_MIN_MIB");
    strata::core::g_vmm_ok = true;
    CHK(N::apply(1) && N::start_state().mode == ONE_POOL_PARENT && !N::elastic_on(), "unset mode -> parent");

    setenv("STRATA_ONE_PLACE_POOL", "elastic", 1);
    setenv("STRATA_ONE_PLACE_POOL_MIN_MIB", "512", 1);
    CHK(N::apply(1) && N::start_state().mode == ONE_POOL_ELASTIC && N::elastic_on(), "elastic mode");
    CHK(N::start_state().min_keep_bytes == (512ULL << 20), "min_keep_bytes 512 MiB");

    N::fall_back("test reason");
    CHK(N::start_state().mode == ONE_POOL_PARENT && !N::elastic_on(), "fall_back -> parent");
    CHK(N::restart(1) && N::start_state().mode == ONE_POOL_ELASTIC && N::elastic_on(), "restart -> elastic");

    strata::core::g_vmm_ok = false;
    CHK(!N::vmm_ready() && N::start_state().mode == ONE_POOL_PARENT, "vmm_ready false -> fall_back");
    strata::core::g_vmm_ok = true;
    unsetenv("STRATA_ONE_PLACE_POOL");
    unsetenv("STRATA_ONE_PLACE_POOL_MIN_MIB");
}

int main() {
    test_helpers_identity();
    test_start_controls();

    int scenarios = 0;
    for (bool prior : {false, true}) {
        for (int swap_mode : {1, 2}) {
            for (uint64_t floor_c : {0ULL, 2ULL, 4ULL}) {
                for (int rmod : {0, 3}) {
                    for (bool kv_fail : {false, true}) {
                        const std::string a = run_elastic_scenario<OldNs>(prior, swap_mode, floor_c, rmod, kv_fail);
                        const std::string b = run_elastic_scenario<NewNs>(prior, swap_mode, floor_c, rmod, kv_fail);
                        ++scenarios;
                        CHK(a == b, "Elastic transcript mismatch scenario=%d prior=%d swap=%d floor=%llu rmod=%d kvfail=%d",
                            scenarios, prior, swap_mode, (unsigned long long) floor_c, rmod, kv_fail);
                    }
                }
            }
        }
    }
    // Verify null d2d_swap on NewNs works without std::bad_function_call (HookBridge sets cp.d2d_swap = nullptr)
    const std::string null_swap_log = run_elastic_scenario<NewNs>(true, 0, 2ULL, 3, false);
    CHK(null_swap_log.find("ensure[4]=1") != std::string::npos && null_swap_log.find("give_back=") != std::string::npos,
        "NewNs null d2d_swap scenario");

    std::printf("mover_ds_test: %d scenarios, %ld checks, %ld failed\n", scenarios, g_checks, g_fail);
    return g_fail == 0 ? 0 : 1;
}
