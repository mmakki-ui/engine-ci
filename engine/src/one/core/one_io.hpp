// Strata. one/core/one_io.hpp - FOLD-REST I1 + I2 (29 Nov 2026): the IO thread set on the P-cores and the direct DMA rule, ONE form. ASD-STE100.
// IO-MOVE (CORE-REDESIGN-14dec section 10.5): the read queue of the store and of the flow (class IoQueueT). Its body is the DeepSeek queue
//   (src/dsv41/ds4_pool.hpp at 5438bda) without a change of logic; its OS calls are in one_os.hpp. ds4_pool.hpp keeps alias rows.
// Parts of the queue: Copyright (c) 2026 Peasant Smith and the Project Maya contributors (MIT; https://github.com/mw00/project-maya, v1.1.17).
// I1 (IO threads on the P-cores): the forms of ds4_model.cu:180-192 (cpu_list), :5118-5121 (io_pcores) and ds4_pool.hpp:283-296 (set_affinity), moved.
//   Switch STRATA_ONE_IO_PCORES (0/1); the old name of the parent switch is an alias row (one-alias.txt); both unset = off = the parent.
// I2 (the card reads a pinned store slot direct, no stage copy): the switch of ds4_model.cu:5037-5040 and the OFF rule of :5155-5157, moved.
//   Switch STRATA_ONE_DIRECT_DMA (0/1); the old name is an alias row (one-alias.txt); both unset = off = the parent. The rule texts are the parent texts.
#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>
#if defined(__linux__)
#include <pthread.h>
#include <sched.h>
#endif

#include "one_core.hpp"   // strata_one_env (the environment, then the profile overlay)
#include "one_io_env.hpp"   // M3: STRATA_ONE_RD_ONE / STRATA_ONE_RD_OLD (the ONE reader; shipped by E3)
#include "one_os.hpp"       // IO-MOVE: the OS calls of the queue

namespace strata::one {

/// a 0/1 switch: the STRATA_ONE_ name (core reader; an old name of the parent reaches it through its alias row, set and atoi != 0)
inline bool one_io_switch(const char* one_key) {
    const char* v = STRATA_ONE_RD_ONE(one_key);   // M3: the ONE reader
    return v != nullptr && ::strata::one::fold::flag(one_key, v);   // a bad value = exit 2
}
inline bool one_io_pcores_on() { return one_io_switch("STRATA_ONE_IO_PCORES"); }
/// M2 (ruling 23:2x, D11): STRATA_ONE_ROUTE_READ = the route of the READ phase (the prompt read, ds4_model.cu:5049): off | link | cpu.
/// link = the card reads the pinned store slot direct (this I2 body); cpu = READ-SPLIT (alias row STRATA_ONE_READ_SPLIT=1). The decode split
/// (ds4_model.cu:11756) keeps STRATA_ONE_ROUTE: the selector is per phase. Unset, "", off or another value here = the parent (the alias table faults a bad value).
inline const char* one_route_read() { return STRATA_ONE_RD_ONE("STRATA_ONE_ROUTE_READ"); }
inline bool one_route_read_is(const char* form) { const char* v = one_route_read(); return v != nullptr && std::strcmp(v, form) == 0; }
inline bool one_direct_dma_on() { return one_route_read_is("link") || one_io_switch("STRATA_ONE_DIRECT_DMA"); }   // M2: form link of ROUTE_READ, or the I2 name (its old name is an alias row)

/// "0-3,8,10-11" -> 0 1 2 3 8 10 11 (the form of ds4_model.cu:180)
inline std::vector<int> one_cpu_list(const std::string& s) {
    std::vector<int> v;
    std::stringstream ss(s);
    std::string part;
    while (std::getline(ss, part, ',')) {
        if (part.empty() || part == "\n") continue;
        const size_t dash = part.find('-');
        const int a = std::atoi(part.c_str());
        const int b = dash == std::string::npos ? a : std::atoi(part.c_str() + dash + 1);
        for (int c = a; c <= b; ++c) v.push_back(c);
    }
    return v;
}
inline std::string one_read_text(const std::string& p) {   // (the form of ds4_model.cu:174)
    std::ifstream f(p);
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}
/// the performance-core threads of a hybrid CPU (Linux: /sys/devices/cpu_core/cpus); empty: not a hybrid CPU, or not Linux
inline std::vector<int> one_pcore_cpus(const char* path = "/sys/devices/cpu_core/cpus") { return one_cpu_list(one_read_text(path)); }

/// M6 (D15, code later): one_pcore_cpus moves to one_lane_pin.hpp and one_pin_threads becomes a loop of lane::pin_thread (one pin for lane and IO).
/// the threads th allowed only on the logical CPUs cpus (Linux); returns the threads it took (the form of ds4_pool.hpp:283)
inline int one_pin_threads(std::vector<std::thread>& th, const std::vector<int>& cpus) {
#if defined(__linux__)
    cpu_set_t set;
    CPU_ZERO(&set);
    for (int c : cpus)
        if (c >= 0 && c < CPU_SETSIZE) CPU_SET(c, &set);
    int n = 0;
    for (auto& t : th) n += pthread_setaffinity_np(t.native_handle(), sizeof(set), &set) == 0 ? 1 : 0;
    return n;
#else
    (void) th;
    (void) cpus;
    return 0;
#endif
}

/// I2: why direct DMA stays OFF for this run (nullptr: it can be on). dma_slots: the store slots registered for DMA (0: no store);
/// sums_on: the store checksums check every copy; n_dev: the cards; copy_mode: NUMA copies. The order and texts are the parent's (ds4_model.cu:5155-5157).
inline const char* one_direct_dma_why(size_t dma_slots, bool sums_on, size_t n_dev, bool copy_mode) {
    if (dma_slots == 0) return "no RAM store slot is registered for DMA (the store's lane-v39a line says why)";
    if (sums_on) return "the store checksum switch is on (lane-v32 checks every copy out of the store; switch it off for direct DMA)";
    if (n_dev != 1 || copy_mode) return "more than one GPU or NUMA copies";
    return nullptr;
}

// ---- the read queue (IO-MOVE) ----
// lane-v27 to lane-v36: the S4 math, its switches and all counters are the family's; the queue reaches them through its hooks H.
inline uint64_t io_sum64(const uint8_t* p, size_t n) {   // (four lanes of multiply / shift over 8-byte words: about 0.2 ms a 3 MB matrix)
    uint64_t h[4] = {0x9E3779B97F4A7C15ull, 0xC2B2AE3D27D4EB4Full, 0x165667B19E3779F9ull, 0x27D4EB2F165667C5ull};
    size_t i = 0;
    for (; i + 32 <= n; i += 32) {
        uint64_t w[4];
        std::memcpy(w, p + i, 32);
        for (int k = 0; k < 4; ++k) {
            h[k] = (h[k] ^ w[k]) * 0xD6E8FEB86659FD93ull;
            h[k] ^= h[k] >> 29;
        }
    }
    uint64_t r = (uint64_t) n;
    for (; i < n; ++i) r = (r ^ (uint64_t) p[i]) * 0x100000001B3ull;
    for (int k = 0; k < 4; ++k) {
        r = (r ^ h[k]) * 0x9FB21C651E98DF25ull;
        r ^= r >> 32;
    }
    return r;
}
/// The hooks of a family for the queue: its names (one_os.hpp IoNames) and the parts for a store slot that holds a converted matrix
/// (LayerGeo s4_rows) and for the counts of the checks. The family's state stays in the family: this base has none and each hook is empty.
struct IoHooks : os::IoNames {
    using Conv = void (*)(int dir, const uint8_t* src, uint8_t* dst, uint32_t rows, uint32_t rb);
    static Conv s4_conv() { return nullptr; }        // the conversion the io threads call (dir +1 pack, -1 unpack; null: none)
    static bool s4_check() { return false; }         // compare each converted matrix with the bytes as read
    static bool s4_seed_w1() { return false; }       // a test of that check: the store's reads left unconverted
    static void count_s4(int) {}                     // 0 / 1: a store read good / bad; 2 / 3: a copy out of the store good / bad
    static long count_refused() { return 0; }        // an unpack refused (rows x row bytes is not the length): the count before it
    static void count_sum(int) {}                    // 0: a copy with the right checksum; 1: a wrong one; 2: and the file not readable
    static long sum_bad() { return 0; }              // the wrong ones so far (the log stops after 32)
    static void count_sum_w1() {}                    // a checksum written by a store read
};
/// File reads on threads of their own, in the order they were pushed, the pusher never waiting: the prompt path's
/// streamed experts (each part of an expert a job), unbuffered where the job has a direct descriptor and its range is
/// not all in the page cache already (the disk straight into dst, the cache neither used nor disturbed), buffered
/// otherwise or when the unbuffered read fails - the bytes land at dst + off % os::kDirectAlign either way.  A job's `left` is
/// counted down when it is done (`bad` set if it failed); wait_any() sleeps until some job finished or the timeout.
template <class H = IoHooks>
class IoQueueT {
public:
    struct Job {
        os::fd_t fd = os::kBadFd, dfd = os::kBadFd;
        uint64_t off = 0, len = 0;
        uint8_t* dst = nullptr;
        std::atomic<int>* left = nullptr;
        std::atomic<bool>* bad = nullptr;
        const uint8_t* mem = nullptr;   // non-null: a copy of len bytes from memory to dst instead of a read
        const void* map = nullptr;      // the range in the file's mapping: all in the page cache, it is read buffered
        uint8_t* keep = nullptr;        // non-null (a read): the len bytes read copied here as well
        bool exact = false;             // the len bytes land exactly at dst (a ring slot: no staging slack around them)
        std::atomic<bool>* cancel = nullptr;   // set before the job starts: it is dropped unread (bad is set, left counted down)
        uint32_t s4_rows = 0, s4_rb = 0;       // (lane-v27) an IQ2_XXS matrix: s4_dir +1 packed into S4 after the move into keep (a store
        int8_t s4_dir = 0;                     //  read), -1 unpacked from mem (S4, the store) into dst instead of the memcpy
        bool s4_verify = false;                //  (DS4_S4_CHECK) dst against the file's bytes (fd, off, len) after a copy out of the store
        // lane-v32: the slot's checksum word of this matrix (null: none).  A store read (keep, no mem) writes it from the bytes as read; a
        // copy out of the store (mem) compares what it copied with it and reads the file (fd, off, len) into dst when they differ
        std::atomic<uint64_t>* sum = nullptr;
        const std::atomic<uint64_t>* sum_ident = nullptr;   // (the slot's layer << 32 | expert as it is now: for the log)
        uint64_t sum_key = 0;                               // (layer / expert / matrix of the matrix this job means)
        int32_t sum_layer = -1, sum_e = -1, sum_r = 0;
        std::chrono::steady_clock::time_point pushed{};   // (DS4_IO_STATS: when it was queued)
        // (the read-path records, ONE trace level 3: the item's first job start and last job end, steady-clock ns - both written before
        //  `left` counts down, so the item they point into is still alive; null: not traced)
        std::atomic<int64_t>* rt0 = nullptr;
        std::atomic<int64_t>* rt1 = nullptr;
    };
    explicit IoQueueT(int n) {
        for (int i = 0; i < n; ++i) th_.emplace_back([this] { loop(); });
    }
    ~IoQueueT() {
        if (st_n_.load() > 0 && os::old_env(H::io_stats) != nullptr)
            std::fprintf(stderr, "io stats: %llu jobs, mean queue wait %.2f ms, read %.2f ms, copy %.2f ms, %.2f MB a job\n",
                         (unsigned long long) st_n_.load(), st_q_.load() / 1000.0 / (double) st_n_.load(),
                         st_r_.load() / 1000.0 / (double) st_n_.load(), st_m_.load() / 1000.0 / (double) st_n_.load(),
                         st_b_.load() / 1e6 / (double) st_n_.load());
        {
            std::lock_guard<std::mutex> lk(mu_);
            quit_ = true;
        }
        cv_.notify_all();
        for (auto& t : th_) t.join();
    }
    /// low: a read that can wait (a guess) - the jobs of the first queue are all taken before any of this one's
    void push(const Job* jobs, int n, bool low = false) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            for (int i = 0; i < n; ++i) {
                (low ? ql_ : q_).push_back(jobs[i]);
                (low ? ql_ : q_).back().pushed = std::chrono::steady_clock::now();
            }
        }
        if (n == 1) cv_.notify_one();
        else cv_.notify_all();
    }
    void wait_any(int us) {
        std::unique_lock<std::mutex> lk(done_mu_);
        const uint64_t seen = done_;
        done_cv_.wait_for(lk, std::chrono::microseconds(us), [&] { return done_ != seen; });
    }
    double busy_ms() const { return busy_us_.load(std::memory_order_relaxed) / 1000.0; }
    /// lane-v39a (DS4_IO_PCORES=1): the queue's threads allowed only on these logical CPUs (Linux); returns the threads it took
    int set_affinity(const std::vector<int>& cpus) { return one_pin_threads(th_, cpus); }   // one/foldrest-I1: the core form
    uint64_t direct_bytes() const { return direct_.load(std::memory_order_relaxed); }
    uint64_t buffered_bytes() const { return buffered_.load(std::memory_order_relaxed); }

private:
    void loop() {
#if defined(_WIN32)
        if (H::io_prio != nullptr && one_getenv(H::io_prio) != nullptr) SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST);   // (a read in flight is the lane's critical path)
#endif
        for (;;) {
            Job j;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&] { return quit_ || !q_.empty() || !ql_.empty(); });
                if (quit_ && q_.empty() && ql_.empty()) return;
                std::deque<Job>& qq = q_.empty() ? ql_ : q_;
                j = qq.front();
                qq.pop_front();
            }
            if (j.cancel != nullptr && j.cancel->load(std::memory_order_acquire)) {   // (dropped unread)
                if (j.bad != nullptr) j.bad->store(true, std::memory_order_release);
                if (j.left != nullptr) j.left->fetch_sub(1, std::memory_order_acq_rel);
                {
                    std::lock_guard<std::mutex> lk(done_mu_);
                    ++done_;
                }
                done_cv_.notify_all();
                continue;
            }
            const auto t0 = std::chrono::steady_clock::now();
            if (j.rt0 != nullptr) {   // (lever/read-trace: the item's first job to start)
                int64_t z = 0;
                (void) j.rt0->compare_exchange_strong(z, (int64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(t0.time_since_epoch()).count(),
                                                      std::memory_order_relaxed);
            }
            const uint64_t lead = j.off % os::kDirectAlign;
            bool ok = false;
            if (j.mem != nullptr) {
                if (j.s4_dir < 0 && (uint64_t) j.s4_rows * (uint64_t) j.s4_rb != j.len) {   // (lane-v34: not this matrix's S4 fields - copied as it lies)
                    if (H::count_refused() < 8)
                        std::fprintf(stderr, "%s: lane-v34: an io job asked for an S4 unpack of %u rows x %u bytes into %llu bytes - refused, copied as it "
                                             "lies (a job with another matrix's S4 fields)\n", H::tag, (unsigned) j.s4_rows, (unsigned) j.s4_rb, (unsigned long long) j.len);
                    j.s4_dir = 0;
                }
                if (j.s4_dir < 0 && j.s4_rows > 0 && H::s4_conv() != nullptr) H::s4_conv()(-1, j.mem, j.dst, j.s4_rows, j.s4_rb);
                else std::memcpy(j.dst, j.mem, (size_t) j.len);
                if (j.s4_verify && H::s4_check()) {   // (lane-v27 DS4_S4_CHECK: C3)
                    thread_local std::vector<uint8_t> fb;
                    fb.resize((size_t) j.len);
                    const bool same = os::pread_full(j.fd, fb.data(), j.len, j.off) && std::memcmp(fb.data(), j.dst, (size_t) j.len) == 0;
                    H::count_s4(same ? 2 : 3);
                    if (!same)
                        std::fprintf(stderr, "%s: S4 check: MISMATCH at C3 (a prompt copy out of the store, %llu bytes at file offset %llu)\n", H::tag,
                                     (unsigned long long) j.len, (unsigned long long) j.off);
                }
                ok = true;
                if (j.sum != nullptr) {   // (lane-v32 C3: what was copied out of the store against the slot's checksum)
                    const bool good = (io_sum64(j.dst, (size_t) j.len) ^ j.sum_key) == j.sum->load(std::memory_order_acquire);
                    H::count_sum(good ? 0 : 1);
                    if (!good) {
                        const uint64_t id = j.sum_ident != nullptr ? j.sum_ident->load(std::memory_order_acquire) : ~0ull;
                        ok = os::pread_full(j.fd, j.dst, j.len, j.off);
                        if (!ok) H::count_sum(2);
                        if (H::sum_bad() <= 32)
                            std::fprintf(stderr, "%s: lane-v32: MISMATCH at C3 - a prompt copy out of the RAM store is not layer %d expert %d matrix %d "
                                                 "(the slot holds layer %d expert %d now): %s\n", H::tag, (int) j.sum_layer, (int) j.sum_e, (int) j.sum_r,
                                         (int) (id >> 32), (int) (uint32_t) id, ok ? "read from the file instead" : "and the file could not be read");
                    }
                }
            } else if (j.exact) {
                // unbuffered through a bounce buffer (the disk reads aligned spans), then the bytes to where they belong
                thread_local std::vector<uint8_t> bounce;
                const uint64_t span = os::direct_span(j.off, j.len);
                if (bounce.size() < span + os::kDirectAlign) bounce.resize((size_t) span + 2 * os::kDirectAlign);
                uint8_t* bp = (uint8_t*) (((uintptr_t) bounce.data() + os::kDirectAlign - 1) & ~(uintptr_t) (os::kDirectAlign - 1));
                if (j.dfd != os::kBadFd && !(j.map != nullptr && os::resident(j.map, (size_t) j.len)) &&
                    os::pread_direct<H>(j.dfd, bp, j.len, j.off)) {
                    std::memcpy(j.dst, bp + lead, (size_t) j.len);
                    ok = true;
                    direct_.fetch_add(j.len, std::memory_order_relaxed);
                } else if (os::pread_par(j.fd, j.dst, j.len, j.off)) {
                    ok = true;
                    buffered_.fetch_add(j.len, std::memory_order_relaxed);
                }
            } else if (j.dfd != os::kBadFd && !(j.map != nullptr && os::resident(j.map, (size_t) j.len)) &&
                       os::pread_direct<H>(j.dfd, j.dst, j.len, j.off)) {   // (the page cache's ones: buffered, below)
                ok = true;
                direct_.fetch_add(j.len, std::memory_order_relaxed);
            } else if (os::pread_par(j.fd, j.dst + lead, j.len, j.off)) {
                ok = true;
                buffered_.fetch_add(j.len, std::memory_order_relaxed);
            }
            const auto t_rd = std::chrono::steady_clock::now();
            // lane-v36: an S4 store read (lane-v27's W1) copies the bytes as read once into orig and packs them from there into the slot
            // (lane-v27 moved them into the slot, then copied the slot to orig: one copy of the matrix more on a demand miss's path)
            const bool s4w = ok && j.keep != nullptr && j.mem == nullptr && j.s4_dir > 0 && j.s4_rows > 0 && H::s4_conv() != nullptr;
            thread_local std::vector<uint8_t> orig, back;
            if (s4w) {
                const uint8_t* rd = j.exact ? j.dst : j.dst + lead;
                orig.assign(rd, rd + j.len);
            } else if (ok && j.keep != nullptr && j.mem == nullptr) std::memmove(j.keep, j.exact ? j.dst : j.dst + lead, (size_t) j.len);
            if (ok && j.keep != nullptr && j.mem == nullptr && j.sum != nullptr) {   // (lane-v32 W1: of the bytes as read, before the S4 pack below)
                j.sum->store(io_sum64(s4w ? orig.data() : j.keep, (size_t) j.len) ^ j.sum_key, std::memory_order_release);
                H::count_sum_w1();
            }
            if (s4w) {   // (lane-v27: W1)
                if (!H::s4_seed_w1()) H::s4_conv()(+1, orig.data(), j.keep, j.s4_rows, j.s4_rb);
                else std::memcpy(j.keep, orig.data(), (size_t) j.len);   // (DS4_S4_SEED=W1: the bytes as read left in the slot, as lane-v27 left them)
                if (H::s4_check()) {
                    back.resize((size_t) j.len);
                    H::s4_conv()(-1, j.keep, back.data(), j.s4_rows, j.s4_rb);
                    const bool same = std::memcmp(back.data(), orig.data(), (size_t) j.len) == 0;
                    H::count_s4(same ? 0 : 1);
                    if (!same) std::fprintf(stderr, "%s: S4 check: MISMATCH at W1 (a store read, %llu bytes at file offset %llu)\n", H::tag,
                                            (unsigned long long) j.len, (unsigned long long) j.off);
                }
            }   // (keep may overlap dst: the store reads in place and moves up)
            {
                static const bool stats = os::old_env(H::io_stats) != nullptr;
                if (stats && j.mem == nullptr && j.cancel == nullptr) {   // (demand reads only)
                    const auto t_end = std::chrono::steady_clock::now();
                    using us = std::chrono::microseconds;
                    st_n_.fetch_add(1);
                    st_q_.fetch_add((uint64_t) std::chrono::duration_cast<us>(t0 - j.pushed).count());
                    st_r_.fetch_add((uint64_t) std::chrono::duration_cast<us>(t_rd - t0).count());
                    st_m_.fetch_add((uint64_t) std::chrono::duration_cast<us>(t_end - t_rd).count());
                    st_b_.fetch_add(j.len);
                }
            }
            busy_us_.fetch_add((uint64_t) std::chrono::duration_cast<std::chrono::microseconds>(
                                   std::chrono::steady_clock::now() - t0).count(),
                               std::memory_order_relaxed);
            if (j.rt1 != nullptr) {   // (lever/read-trace: the item's last job end so far - before `left` counts down)
                const int64_t te = (int64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(
                                       std::chrono::steady_clock::now().time_since_epoch()).count();
                int64_t cur = j.rt1->load(std::memory_order_relaxed);
                while (te > cur && !j.rt1->compare_exchange_weak(cur, te, std::memory_order_relaxed)) {
                }
            }
            if (!ok && j.bad != nullptr) j.bad->store(true, std::memory_order_release);
            if (j.left != nullptr) j.left->fetch_sub(1, std::memory_order_acq_rel);
            {
                std::lock_guard<std::mutex> lk(done_mu_);
                ++done_;
            }
            done_cv_.notify_all();
        }
    }
    std::vector<std::thread> th_;
    std::mutex mu_, done_mu_;
    std::condition_variable cv_, done_cv_;
    std::deque<Job> q_, ql_;
    uint64_t done_ = 0;
    bool quit_ = false;
    std::atomic<uint64_t> busy_us_{0}, direct_{0}, buffered_{0};
    std::atomic<uint64_t> st_n_{0}, st_q_{0}, st_r_{0}, st_m_{0}, st_b_{0};   // DS4_IO_STATS: jobs, queue wait / read / copy us, bytes
};

}  // namespace strata::one
