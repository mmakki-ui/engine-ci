// lane_stream_test.cpp - Host test for core stream-split lane (one_lane_pool.hpp + one_lane.hpp).
// Tests: ring parity (stream-split grouping, ent_cap, reduction order, empty skip, lane_skip, idle_step),
// fault-before-seq invariant, ring_wait_step, and lanetrace::Call (LC) emission.
#include "one_lane_pool.hpp"
#include "one_lane.hpp"
#include "../trace/one_trace_lane.hpp"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace lane = ::strata::one::lane;
namespace pool = ::strata::one::lane::pool;

static int g_checks = 0, g_fails = 0;
#define CHK(cond, ...)                                                               \
    do {                                                                             \
        ++g_checks;                                                                  \
        if (!(cond)) {                                                               \
            ++g_fails;                                                               \
            std::fprintf(stderr, "FAIL line %d: ", __LINE__);                        \
            std::fprintf(stderr, __VA_ARGS__);                                       \
            std::fprintf(stderr, "\n");                                              \
        }                                                                            \
    } while (0)

struct FakeRingPort {
    static constexpr int kEntMax = 16;
    static constexpr int kRing = 8;
    static constexpr int kWin = 4;
    static constexpr int kPicks = 4;
    static constexpr int kDim = 16;
    using Ent = lane::RingEnt<kEntMax>;

    struct ReqSlot {
        volatile unsigned seq = 0;
        int T = 1;
        int layer = 0;
        int lp_k = 0;
        int k = 4;
        int ent_cap = 2;
        bool empty_skip = false;
        bool skip_compute = false;
        bool fault_mid_reduce = false;
        int ids[kWin][kPicks] = {};
        float w[kWin][kPicks] = {};
        float x[kWin][kDim] = {};
    };
    struct RespSlot {
        volatile unsigned seq = 0;
        int fault = 0;
        int cpu[kWin] = {};
        float part[kWin][kDim] = {};
    };

    ReqSlot reqs[kRing] = {};
    RespSlot resps[kRing] = {};
    std::atomic<bool> quit_flag{false};
    std::atomic<bool> idle_pending{false};
    std::atomic<int> idle_ran{0};
    std::atomic<bool> fault_flag{false};

    int cur_li = -1;
    int cur_T = 1;
    int cur_skip_slot = -1;
    bool cur_skip_compute = false;
    bool cur_fault_mid_reduce = false;

    std::vector<float> yd;
    std::vector<Ent> last_ents;
    std::vector<int> compute_calls;
    std::vector<int> before_publish_calls;
    std::vector<int> after_compute_calls;
    std::atomic<int> after_publish_count{0};

    bool quit() const { return quit_flag.load(std::memory_order_acquire); }
    const volatile unsigned* req_seq(unsigned next) const { return &reqs[next % kRing].seq; }
    bool idle_step() {
        if (!idle_pending.exchange(false, std::memory_order_acq_rel)) return false;
        idle_ran.fetch_add(1, std::memory_order_release);
        return true;
    }
    long spin_ms() const { return 1; }
    int nap_us() const { return 20; }
    bool hires_nap() const { return false; }

    void begin_req(unsigned next, int* li, int* lp_k, int* T) {
        const ReqSlot& r = reqs[next % kRing];
        RespSlot& rp = resps[next % kRing];
        *T = std::max(1, std::min(kWin, r.T));
        *lp_k = r.lp_k;
        *li = r.empty_skip ? -1 : r.layer;
        cur_li = *li;
        cur_T = *T;
        cur_skip_compute = r.skip_compute;
        cur_fault_mid_reduce = r.fault_mid_reduce;
        for (int t = 0; t < *T; ++t) rp.cpu[t] = 0;
    }
    void before_layer(unsigned, int, int) {}
    int layer_k(int li) const { (void) li; return 4; }
    bool take_pick(unsigned next, int, int t, int i, int* e_out, float* w_out) {
        const ReqSlot& r = reqs[next % kRing];
        if (i >= r.k) return false;
        const int e = r.ids[t][i];
        if (e < 0) return false;   // negative = VRAM / skipped expert
        *e_out = e;
        *w_out = r.w[t][i];
        return true;
    }
    int ent_cap(int) const { return 2; }
    void after_split(unsigned, int, int, const std::vector<Ent>& ents, const float*, const int*, int) {
        last_ents = ents;
    }
    bool lane_skip() const { return cur_skip_compute; }
    int64_t layer_bytes(int li) const { return (int64_t) (li + 1) * 4096; }

    const float* compute(unsigned next, int li, int, const std::vector<Ent>& ents, const float*, int nslots) {
        compute_calls.push_back((int) next);
        const ReqSlot& r = reqs[next % kRing];
        yd.assign((size_t) nslots * kDim, 0.0f);
        for (const Ent& en : ents) {
            for (int i = 0; i < en.n; ++i) {
                const int sl = en.slot0 + i;
                const int t = en.tok[i];
                for (int d = 0; d < kDim; ++d) {
                    yd[(size_t) sl * kDim + (size_t) d] = r.x[t][d] * (float) (en.e + 1) + (float) (li + 1) * 0.25f + (float) d * 0.01f;
                }
            }
        }
        return yd.data();
    }
    int dim() const { return kDim; }
    float* resp_part(unsigned next, int t) { return resps[next % kRing].part[t]; }
    void set_cpu_flag(unsigned next, int t, int v) {
        resps[next % kRing].cpu[t] = v;
        if (cur_fault_mid_reduce && t == 0) {
            fault_flag.store(true, std::memory_order_release);
        }
    }
    bool skip_slot(int sl) const { return sl == cur_skip_slot; }
    bool faulted() const { return fault_flag.load(std::memory_order_acquire); }
    void after_compute(unsigned next, int, int, int, const std::vector<Ent>&) {
        after_compute_calls.push_back((int) next);
    }
    void before_publish(unsigned next, int) {
        before_publish_calls.push_back((int) next);
    }
    int* resp_fault_ptr(unsigned next) { return &resps[next % kRing].fault; }
    int* resp_cpu_ptr(unsigned next) { return resps[next % kRing].cpu; }
    int win_cap() const { return kWin; }
    volatile unsigned* resp_seq_ptr(unsigned next) { return &resps[next % kRing].seq; }
    void after_publish() { after_publish_count.fetch_add(1, std::memory_order_release); }
};

static uint32_t f32_bits(float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, 4);
    return u;
}

static void wait_resp(const FakeRingPort& port, unsigned seq) {
    const FakeRingPort::RespSlot& rp = port.resps[seq % FakeRingPort::kRing];
    while (rp.seq != seq) {
        std::this_thread::yield();
    }
    std::atomic_thread_fence(std::memory_order_acquire);
}

static void test_ring_wait_step() {
    std::atomic<unsigned> seq{0};
    const auto last = std::chrono::steady_clock::now() - std::chrono::milliseconds(5);
    std::thread w([&] {
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
        seq.store(1u, std::memory_order_release);
    });
    const volatile unsigned* p = reinterpret_cast<const volatile unsigned*>(&seq);
    while (*p != 1u) {
        pool::ring_wait_step(p, 1u, last, 1, 20, false);
    }
    w.join();
    CHK(*p == 1u, "ring_wait_step did not wake on seq==1");
}

static void test_parity_and_fault() {
    FakeRingPort port;
    std::thread srv([&] { lane::serve_ring(port); });

    // Idle step test before first request
    port.idle_pending.store(true, std::memory_order_release);
    for (int i = 0; i < 2000 && port.idle_ran.load(std::memory_order_acquire) == 0; ++i) {
        std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
    CHK(port.idle_ran.load(std::memory_order_acquire) == 1, "idle_step did not run");

    // Req 1: T=3, duplicate experts + ent_cap=2 split + t=2 has no CPU pick when e<0
    {
        auto& r = port.reqs[1 % FakeRingPort::kRing];
        r = FakeRingPort::ReqSlot{};
        r.T = 3;
        r.layer = 2;
        r.lp_k = 1;
        // t=0 picks: e=5 (0.4), e=2 (0.6), VRAM (-1), VRAM (-1)
        r.ids[0][0] = 5; r.w[0][0] = 0.4f;
        r.ids[0][1] = 2; r.w[0][1] = 0.6f;
        r.ids[0][2] = -1; r.ids[0][3] = -1;
        // t=1 picks: e=5 (0.3), e=9 (0.7)
        r.ids[1][0] = 5; r.w[1][0] = 0.3f;
        r.ids[1][1] = 9; r.w[1][1] = 0.7f;
        r.ids[1][2] = -1; r.ids[1][3] = -1;
        // t=2 picks: e=5 (0.5), VRAM (-1)
        r.ids[2][0] = 5; r.w[2][0] = 0.5f;
        r.ids[2][1] = -1; r.ids[2][2] = -1; r.ids[2][3] = -1;
        for (int t = 0; t < 3; ++t)
            for (int d = 0; d < FakeRingPort::kDim; ++d) r.x[t][d] = 0.1f * (float) (t + 1) + 0.01f * (float) d;

        std::atomic_thread_fence(std::memory_order_release);
        r.seq = 1;
        wait_resp(port, 1);

        const auto& rp = port.resps[1 % FakeRingPort::kRing];
        CHK(rp.fault == 0, "req 1 unexpected fault");
        CHK(rp.cpu[0] == 1 && rp.cpu[1] == 1 && rp.cpu[2] == 1 && rp.cpu[3] == 0, "req 1 cpu flags");
        // Verify ent split order: e=2 (t=0), e=5 (t=0,1), e=5 (t=2), e=9 (t=1)
        CHK(port.last_ents.size() == 4, "req 1 expected 4 ents, got %zu", port.last_ents.size());
        if (port.last_ents.size() == 4) {
            CHK(port.last_ents[0].e == 2 && port.last_ents[0].n == 1 && port.last_ents[0].tok[0] == 0, "ent 0");
            CHK(port.last_ents[1].e == 5 && port.last_ents[1].n == 2 && port.last_ents[1].tok[0] == 0 && port.last_ents[1].tok[1] == 1, "ent 1");
            CHK(port.last_ents[2].e == 5 && port.last_ents[2].n == 1 && port.last_ents[2].tok[0] == 2, "ent 2");
            CHK(port.last_ents[3].e == 9 && port.last_ents[3].n == 1 && port.last_ents[3].tok[0] == 1, "ent 3");
        }
        // Verify bit-exact reduction order (slot 0: e=2,t=0; slot 1: e=5,t=0; slot 2: e=5,t=1; slot 3: e=5,t=2; slot 4: e=9,t=1)
        for (int d = 0; d < FakeRingPort::kDim; ++d) {
            const float y0 = (r.x[0][d] * 3.0f + 3.0f * 0.25f + d * 0.01f);
            const float y1 = (r.x[0][d] * 6.0f + 3.0f * 0.25f + d * 0.01f);
            float exp0 = 0.0f;
            exp0 += 0.6f * y0;
            exp0 += 0.4f * y1;
            CHK(f32_bits(rp.part[0][d]) == f32_bits(exp0), "req 1 bit-exact t=0 d=%d", d);
        }
    }

    // Req 2: T=2 where t=1 has only VRAM picks -> rp.cpu[1] must stay 0; also skip_slot test
    port.cur_skip_slot = 0; // skips slot 0 (which is e=1, t=0)
    {
        auto& r = port.reqs[2 % FakeRingPort::kRing];
        r = FakeRingPort::ReqSlot{};
        r.T = 2;
        r.layer = 1;
        r.ids[0][0] = 1; r.w[0][0] = 0.5f;
        r.ids[0][1] = 4; r.w[0][1] = 0.5f;
        r.ids[0][2] = -1; r.ids[0][3] = -1;
        for (int i = 0; i < 4; ++i) r.ids[1][i] = -1;
        for (int d = 0; d < FakeRingPort::kDim; ++d) r.x[0][d] = 1.0f;

        std::atomic_thread_fence(std::memory_order_release);
        r.seq = 2;
        wait_resp(port, 2);

        const auto& rp = port.resps[2 % FakeRingPort::kRing];
        CHK(rp.cpu[0] == 1 && rp.cpu[1] == 0, "req 2 cpu flags (%d, %d)", rp.cpu[0], rp.cpu[1]);
        const float y_e4 = (1.0f * 5.0f + 2.0f * 0.25f);
        CHK(f32_bits(rp.part[0][0]) == f32_bits(0.5f * y_e4), "req 2 skip_slot(0) failed");
    }
    port.cur_skip_slot = -1;

    // Req 3: empty_skip (li < 0) -> no compute, cpu[]==0, before_publish still runs
    {
        auto& r = port.reqs[3 % FakeRingPort::kRing];
        r = FakeRingPort::ReqSlot{};
        r.T = 2;
        r.empty_skip = true;
        std::atomic_thread_fence(std::memory_order_release);
        r.seq = 3;
        wait_resp(port, 3);
        const auto& rp = port.resps[3 % FakeRingPort::kRing];
        CHK(rp.fault == 0 && rp.cpu[0] == 0 && rp.cpu[1] == 0, "req 3 empty skip");
        CHK(port.compute_calls.size() == 2, "req 3 must not call compute");
        CHK(port.before_publish_calls.size() == 3, "req 3 must call before_publish");
    }

    // Req 4: lane_skip == true -> no compute, cpu[]==0
    {
        auto& r = port.reqs[4 % FakeRingPort::kRing];
        r = FakeRingPort::ReqSlot{};
        r.T = 1;
        r.layer = 0;
        r.skip_compute = true;
        r.ids[0][0] = 3; r.w[0][0] = 1.0f;
        r.ids[0][1] = -1; r.ids[0][2] = -1; r.ids[0][3] = -1;
        std::atomic_thread_fence(std::memory_order_release);
        r.seq = 4;
        wait_resp(port, 4);
        const auto& rp = port.resps[4 % FakeRingPort::kRing];
        CHK(rp.fault == 0 && rp.cpu[0] == 0, "req 4 lane_skip");
        CHK(port.compute_calls.size() == 2, "req 4 must not call compute");
    }

    // Req 5..10: ring wraparound monotonicity
    for (unsigned s = 5; s <= 10; ++s) {
        auto& r = port.reqs[s % FakeRingPort::kRing];
        r = FakeRingPort::ReqSlot{};
        r.T = 1;
        r.layer = (int) (s % 4);
        r.ids[0][0] = (int) s; r.w[0][0] = 1.0f;
        r.ids[0][1] = -1; r.ids[0][2] = -1; r.ids[0][3] = -1;
        std::atomic_thread_fence(std::memory_order_release);
        r.seq = s;
        wait_resp(port, s);
        CHK(port.resps[s % FakeRingPort::kRing].cpu[0] == 1, "req %u wrap cpu[0]", s);
    }

    // Req 11: fault mid-reduce -> fault==1 and ALL cpu[0..kWin-1]==0 before seq==11
    {
        auto& r = port.reqs[11 % FakeRingPort::kRing];
        r = FakeRingPort::ReqSlot{};
        r.T = 4;
        r.layer = 1;
        r.fault_mid_reduce = true;
        for (int t = 0; t < 4; ++t) {
            r.ids[t][0] = 2 + t; r.w[t][0] = 1.0f;
            r.ids[t][1] = -1; r.ids[t][2] = -1; r.ids[t][3] = -1;
        }
        std::atomic_thread_fence(std::memory_order_release);
        r.seq = 11;
        wait_resp(port, 11);
        const auto& rp = port.resps[11 % FakeRingPort::kRing];
        CHK(rp.fault == 1, "req 11 expected fault==1 before seq");
        for (int t = 0; t < FakeRingPort::kWin; ++t) {
            CHK(rp.cpu[t] == 0, "req 11 cpu[%d] must be 0 on fault", t);
        }
    }

    port.quit_flag.store(true, std::memory_order_release);
    srv.join();
    CHK(port.after_publish_count.load(std::memory_order_acquire) == 11, "after_publish count");
}

static void test_lanetrace(const char* trace_base) {
    CHK(::strata_ot_init_state(::strata_ot_global(), trace_base, "1", "256", "0", stderr) == 0, "ot init");
    CHK(::strata::lanetrace::on(), "lanetrace must be on");

    FakeRingPort port;
    std::thread srv([&] { lane::serve_ring(port); });

    auto& r1 = port.reqs[1 % FakeRingPort::kRing];
    r1 = FakeRingPort::ReqSlot{};
    r1.T = 2; r1.layer = 3; r1.lp_k = 2;
    r1.ids[0][0] = 1; r1.w[0][0] = 0.5f; r1.ids[0][1] = 2; r1.w[0][1] = 0.5f; r1.ids[0][2] = -1; r1.ids[0][3] = -1;
    r1.ids[1][0] = 1; r1.w[1][0] = 1.0f; r1.ids[1][1] = -1; r1.ids[1][2] = -1; r1.ids[1][3] = -1;
    std::atomic_thread_fence(std::memory_order_release);
    r1.seq = 1;
    wait_resp(port, 1);

    // Empty request must NOT emit LC
    auto& r2 = port.reqs[2 % FakeRingPort::kRing];
    r2 = FakeRingPort::ReqSlot{};
    r2.T = 1; r2.empty_skip = true;
    std::atomic_thread_fence(std::memory_order_release);
    r2.seq = 2;
    wait_resp(port, 2);

    port.quit_flag.store(true, std::memory_order_release);
    srv.join();

    const strata_ot_state* st = ::strata_ot_global();
    int lc_count = 0;
    for (uint32_t i = st->tail; i < st->head; ++i) {
        const strata_ot_rec& rec = st->ring[i % st->cap];
        if (rec.tp == STRATA_OT_LC) {
            ++lc_count;
            CHK(rec.a == 2, "LC mode=%u != 2", (unsigned) rec.a);
            CHK(rec.b == 2, "LC phase=%u != 2", (unsigned) rec.b);
            CHK(rec.i[0] >= 1, "LC call=%d", rec.i[0]);
            CHK(rec.i[1] == 3, "LC layer=%d != 3", rec.i[1]);
            CHK(rec.i[2] == 2, "LC M=%d != 2", rec.i[2]);
            CHK(rec.i[3] == 3, "LC jobs(nslots)=%d != 3", rec.i[3]);
            CHK(rec.i[4] == 2, "LC entries=%d != 2", rec.i[4]);
            CHK(rec.t[7] == 2LL * 4LL * 4096LL, "LC bytes=%lld", (long long) rec.t[7]);
            CHK(rec.t[1] > 0 && rec.t[1] <= rec.t[2] && rec.t[2] <= rec.t[3] && rec.t[3] <= rec.t[4] && rec.t[4] <= rec.t[5] && rec.t[5] <= rec.t[0], "LC timestamp order");
            CHK(rec.t[6] == -1, "first LC idle=%lld != -1", (long long) rec.t[6]);
        }
    }
    CHK(lc_count == 1, "expected 1 LC record, got %d", lc_count);
    ::strata_ot_close(::strata_ot_global());
}

int main(int argc, char** argv) {
    if (argc >= 3 && std::strcmp(argv[1], "--trace") == 0) {
        test_lanetrace(argv[2]);
    } else {
        test_ring_wait_step();
        test_parity_and_fault();
    }
    std::printf("lane_stream_test: %d checks, %d fails\n", g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}
