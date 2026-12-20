// core/one_lane_pool.hpp - WP6, 29 Nov 2026. The CPU lane pool, moved with its bytes from src/dsv41/ds4_pool.hpp (the lines between
// 'inline void cpu_relax()' and the end of class Pool). Diff to the DeepSeek text: the include of ds4_os.hpp is not used, os::pin_thread is
// ::strata::one::lane::pin_thread (one_lane_pin.hpp), and each std::getenv is ::strata::one::lane::env (one_lane_env.hpp). The namespace strata::ds4 is strata::one::lane::pool (WP6 rev c: no model name in the core). Nothing else.
#pragma once

#include <cstdlib>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>
#if defined(_MSC_VER)
#include <intrin.h>
#endif
#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

#include "one_lane_env.hpp"
#include "one_env.hpp"   // R1F: strata::one::env::inum (a bad value = [one-fault], exit 2)
#include "one_lane_pin.hpp"
#include "one_lane_wait.hpp"   // one/inv-misc LWAIT rev1 (M6): the ONE reader of STRATA_ONE_LANE_WAIT

namespace strata::one::lane::pool {

inline void cpu_relax() {
#if defined(_MSC_VER)
    _mm_pause();
#elif defined(__x86_64__) || defined(_M_X64)
    __builtin_ia32_pause();
#endif
}

// lane-v6: how a waiting lane thread waits.  DS4_LANE_WAIT=spin: pause loops (as before); default where the CPU has WAITPKG (Intel
// Tremont / Alder Lake and later): UMONITOR on the watched line, a re-check, then UMWAIT in C0.2 until a write to that line (another
// core's store, the card's PCIe write) or a deadline of 20000 TSC cycles (the kernel may cap it lower: umwait_control/max_time) - the
// core idles at low power instead of issuing pauses, so the cores that work keep the package's power and the waiting core's SMT sibling
// its issue slots.  Nothing computed changes; the thread re-checks what it waits for after every wake.
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#define ONE_HAVE_UMWAIT 1
inline void lane_arm(const volatile void* p) { __asm__ volatile("umonitor %0" : : "r"(p) : "memory"); }
inline void lane_sleep(unsigned long long cycles) {
    const unsigned long long t = __builtin_ia32_rdtsc() + cycles;
    __asm__ volatile("umwait %0" : : "r"(0u), "a"((unsigned) t), "d"((unsigned) (t >> 32)) : "memory", "cc");
}
inline bool lane_umwait_on() {
    static const bool on = [] {
        if (::strata::one::lane::pool_spin()) return false;   // one/inv-misc LWAIT rev1 (M6): the ONE reader of STRATA_ONE_LANE_WAIT (same rule: spin = no UMWAIT; the WP6F lines below stay)
        const char* v = ::strata::one::lane::env("STRATA_ONE_LANE_WAIT");
        if (v != nullptr && std::strcmp(v, "spin") == 0) return false;
        unsigned a = 7, b = 0, c = 0, d = 0;
        __asm__ volatile("cpuid" : "+a"(a), "=b"(b), "+c"(c), "=d"(d));
        return ((c >> 5) & 1u) != 0;   // CPUID.(7, 0):ECX.WAITPKG (the ECX in was 0)
    }();
    return on;
}
#endif

// CORE-LANE-STREAM: shared ring-wait spin/UMWAIT/nap step for GPU-polled lane service threads.
// spin_ms and nap_us are caller/pair data (zero hardcoded policy defaults in core).
inline void ring_nap_us(int nap_us, bool hires) {
#if defined(_WIN32)
    if (hires) {
        static HANDLE tmr = CreateWaitableTimerExW(nullptr, nullptr, 0x2 /* CREATE_WAITABLE_TIMER_HIGH_RESOLUTION */, TIMER_ALL_ACCESS);
        if (tmr != nullptr) {
            LARGE_INTEGER due;
            due.QuadPart = -(LONGLONG) nap_us * 10;
            SetWaitableTimer(tmr, &due, 0, nullptr, nullptr, FALSE);
            WaitForSingleObject(tmr, 5);
            return;
        }
    }
#else
    (void) hires;
#endif
    std::this_thread::sleep_for(std::chrono::microseconds(nap_us));
}

inline void ring_wait_step(const volatile unsigned* seq_ptr, unsigned want,
                           std::chrono::steady_clock::time_point last,
                           long spin_ms, int nap_us, bool hires) {
#if defined(ONE_HAVE_UMWAIT)
    if (lane_umwait_on()) {
        lane_arm(seq_ptr);
        if (*seq_ptr != want) lane_sleep(20000);
    } else
#endif
    cpu_relax();
    if (std::chrono::steady_clock::now() - last > std::chrono::milliseconds(spin_ms)) {
        ring_nap_us(nap_us, hires);
    }
}
/* U-ADAPT-CORE: the spin time of a pool that is made with no value: the row pair.lane.spin_us (the box carries 200); no row reads 0 = the workers sleep at once. */
inline int lane_spin_default() { return (int) one_row("pair.lane.spin_us"); }
inline int lane_spin_us(int dflt) {   // DS4_LANE_SPIN_US: the lane pools' workers' time before they sleep (default: the caller's)
    static const int v = [] {
        const char* e = ::strata::one::lane::env("STRATA_ONE_LANE_SPIN_US");
        if (e == nullptr) return -1;
        if (*e == 0) return 0;   // set and empty: 0, as before
        return (int) ::strata::one::env::inum("STRATA_ONE_LANE_SPIN_US", e, 0L, 2147483647L);   // R1F: a bad value = exit 2
    }();
    return v >= 0 ? v : dflt;
}

class Pool {
public:
    explicit Pool(int n, const std::vector<int>& cpus = {}, int spin_us = lane_spin_default()) : spin_us_(spin_us) {
        for (int i = 0; i < n; ++i) {
            th_.emplace_back([this] { loop(); });
            if (!cpus.empty()) ::strata::one::lane::pin_thread(th_.back(), cpus[(size_t) i % cpus.size()]);
        }
    }
    ~Pool() {
        quit_.store(true);
        {
            std::lock_guard<std::mutex> lk(mu_);
        }
        cv_.notify_all();
        for (auto& t : th_) t.join();
    }
    int size() const { return (int) th_.size() + 1; }

    void run(int n, const std::function<void(int)>& fn) {
        start(n, fn);
        help();
        wait();
    }
    /// The batch goes to the workers; the caller may help() and must wait() before fn goes out of scope.  (Two pools
    /// - one a NUMA node - run at once this way: start both, help one, wait for both.)
    void start(int n, const std::function<void(int)>& fn) {
        n_ = n;
        if (n <= 0) return;
        const uint64_t g = (gen_.load(std::memory_order_relaxed) + 1) & 0xffffffffu;
        ticket_.store((g << 32) | 0x7fffffffu, std::memory_order_seq_cst);
        fn_ = &fn;
        total_.store(n, std::memory_order_release);
        done_.store(0, std::memory_order_relaxed);
        ticket_.store(g << 32, std::memory_order_release);
        gen_.store(g, std::memory_order_release);
        // (store -> load: without the fence x86 may read sleeping_ before gen_ is visible, and a worker going to sleep
        // at that instant - its fetch_add, then gen_ - misses both the generation and the notify)
        std::atomic_thread_fence(std::memory_order_seq_cst);
        if (sleeping_.load(std::memory_order_acquire) > 0) {
            std::lock_guard<std::mutex> lk(mu_);
            cv_.notify_all();
        }
    }
    void help() {
        if (n_ > 0) work(gen_.load(std::memory_order_acquire));
    }
    void wait() {
        if (n_ <= 0) return;
        while (done_.load(std::memory_order_acquire) < n_) {
#if defined(ONE_HAVE_UMWAIT)
            if (lane_umwait_on()) {   // (lane-v6: armed first, then re-checked - a job that ended in between is not slept over)
                lane_arm(&done_);
                if (done_.load(std::memory_order_acquire) < n_) lane_sleep(20000);
                continue;
            }
#endif
            cpu_relax();
        }
        n_ = 0;
    }

private:
    void work(uint64_t g) {
        for (;;) {
            uint64_t t = ticket_.load(std::memory_order_acquire);
            if ((t >> 32) != g) return;
            const int n = total_.load(std::memory_order_acquire);
            if ((int) (t & 0xffffffffu) >= n) return;
            if (!ticket_.compare_exchange_weak(t, t + 1, std::memory_order_acq_rel)) continue;
            (*fn_)((int) (t & 0xffffffffu));
            done_.fetch_add(1, std::memory_order_acq_rel);
        }
    }
    void loop() {
        uint64_t seen = 0;   // (gen_ at construction: a batch start()ed before this thread first ran is still new)
        for (;;) {
            const auto t0 = std::chrono::steady_clock::now();
            uint64_t g;
            for (;;) {
                g = gen_.load(std::memory_order_acquire);
                if (g != seen || quit_.load(std::memory_order_relaxed)) break;
#if defined(ONE_HAVE_UMWAIT)
                if (lane_umwait_on()) {   // (lane-v6: armed, re-checked, then UMWAIT until gen_'s line is written)
                    lane_arm(&gen_);
                    if (gen_.load(std::memory_order_acquire) == seen && !quit_.load(std::memory_order_relaxed)) lane_sleep(20000);
                } else
#endif
                cpu_relax();
                if (std::chrono::steady_clock::now() - t0 > std::chrono::microseconds(spin_us_)) {
                    std::unique_lock<std::mutex> lk(mu_);
                    sleeping_.fetch_add(1);
                    cv_.wait(lk, [&] { return gen_.load() != seen || quit_.load(); });
                    sleeping_.fetch_sub(1);
                }
            }
            if (quit_.load()) return;
            seen = g;
            work(g);
        }
    }

    std::vector<std::thread> th_;
    int spin_us_;
    int n_ = 0;   // the current batch's size (the caller's side)
    const std::function<void(int)>* fn_ = nullptr;
    alignas(64) std::atomic<uint64_t> ticket_{0};
    alignas(64) std::atomic<uint64_t> gen_{0};
    alignas(64) std::atomic<int> total_{0};
    alignas(64) std::atomic<int> done_{0};
    std::atomic<int> sleeping_{0};
    std::atomic<bool> quit_{false};
    std::mutex mu_;
    std::condition_variable cv_;
};

}  // namespace strata::one::lane::pool
