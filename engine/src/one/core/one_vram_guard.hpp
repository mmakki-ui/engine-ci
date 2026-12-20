/* core/one_vram_guard.hpp - UB-T2: the live VRAM pressure guard of the one engine (FABLE-PLAN-2040 19.12 B2). ASD-STE100.
 * REUSE: upstream strata e58377e15 + cdbe2c27e: engine/include/strata/platform/vram_guard.hpp (VramPolicy, VramGuard, the snapshot and advice
 * records, copied with the names kept) and engine/src/platform/vram_guard.cpp (read, poll, poll_now, spare_for_growth, report_applied).
 * NOT ported: the Windows DXGI and PDH reader (upstream vram_guard.cpp 29-35, 56-222). The box is Linux: the source is the driver query only.
 * The guard tells a model adapter the headroom of one card, when to shed (Shed N) and when it may take back (MayReclaim N).
 * It holds no model type and no CUDA type: the caller gives the driver query (one_vram_guard_cuda.hpp gives it for CUDA).
 * Header only: no link-list edit in the two builds. The runner side of e58377e15 (poll in the KV request, shed, regrow: ink_runner.cuh +69) is
 * the pool adapter of unit B1b/B1c; it calls poll(), spare_for_growth() and report_applied() below.
 * Switches (read by the one env reader; unset = parent = no guard, no sample, no output):
 *   STRATA_ONE_VRAM_GUARD=0|1   (alias STRATA_INK_VRAM_GUARD, tag ink)       1 starts the guard; 0 = off
 *   STRATA_ONE_VRAM_LOW_MIB     64..4096  (alias STRATA_INK_VRAM_LOW_MIB)    below this headroom: shed
 *   STRATA_ONE_VRAM_HIGH_MIB    128..8192 (alias STRATA_INK_VRAM_HIGH_MIB)   above this headroom for a dwell time: may reclaim
 * A bad value or LOW >= HIGH: one [one-fault] line, exit 2. Compiles as C++17. */
#ifndef STRATA_ONE_VRAM_GUARD_HPP
#define STRATA_ONE_VRAM_GUARD_HPP
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <mutex>
#include "one_env.hpp"
#include "one_place.hpp"   // U-ADAPT-CORE: one_row (the kept data rows pair.vram_guard.*)

namespace strata::one::vg {

using VramDriverMemFn = bool (*)(void* ctx, size_t* free_b, size_t* total_b);
using VramClockFn = uint64_t (*)(void* ctx);   // milliseconds, monotonic; null = steady_clock

struct VramGuardConfig {
    int device = 0;
    VramDriverMemFn driver_mem = nullptr;
    void* driver_ctx = nullptr;
    // U-ADAPT-CORE: no value lives here. The band, the period and the reclaim steps are the rows pair.vram_guard.* (vram_guard_start reads them).
    uint64_t low_mib = 0, target_mib = 0, high_mib = 0;   // low < target < high: no flapping (target 0 = the middle)
    uint32_t period_ms = 0;
    uint64_t chunk_bytes = 2ull << 20;
    uint64_t max_reclaim_step_mib = 0;
    uint32_t reclaim_dwell_ms = 0, reclaim_step_gap_ms = 0, quiet_after_pressure_ms = 0;
    VramClockFn now_ms = nullptr;
    void* clock_ctx = nullptr;
};

struct VramSnapshot {
    enum Source : int { None = 0, Driver = 1 };
    uint64_t budget_bytes = 0, used_bytes = 0, headroom_bytes = 0, driver_free = 0, driver_total = 0;
    int source = None;
};

struct VramAdvice {
    enum Kind : int { None = 0, Shed = 1, MayReclaim = 2 };
    int kind = None;
    uint64_t bytes = 0;      // multiple of the chunk size
    bool sampled = false;    // false: the period had not passed
    VramSnapshot snap;
};

struct VramPolicyConfig {
    uint64_t low = 0, target = 0, high = 0, max_reclaim_step = 0;   // bytes (U-ADAPT-CORE: no value lives here; the rows pair.vram_guard.* give them)
    uint64_t chunk = 2ull << 20;
    uint32_t reclaim_dwell_ms = 0, reclaim_step_gap_ms = 0, quiet_after_pressure_ms = 0;
};

/* The decision (pure: no OS call, no clock). Shed brings the headroom up to target at once; MayReclaim brings it down in steps,
 * only after the headroom was above high for a dwell time, with a quiet time after any pressure. */
class VramPolicy {
public:
    VramPolicy() = default;
    void configure(const VramPolicyConfig& c) {
        c_ = c;
        if (c_.chunk == 0) c_.chunk = 1;
        if (c_.high < c_.low + 2 * c_.chunk) c_.high = c_.low + 2 * c_.chunk;
        if (c_.target <= c_.low || c_.target >= c_.high) c_.target = c_.low + (c_.high - c_.low) / 2;
        above_ = have_pressure_ = have_reclaim_ = false;
    }
    const VramPolicyConfig& config() const { return c_; }
    VramAdvice advise(const VramSnapshot& s, uint64_t now_ms, uint64_t can_reclaim = ~0ull) {
        VramAdvice a;
        a.snap = s;
        a.sampled = true;
        if (s.source == VramSnapshot::None) return a;
        const uint64_t h = s.headroom_bytes;
        if (h < c_.low) {
            above_ = false; have_pressure_ = true; pressure_ms_ = now_ms;
            a.kind = VramAdvice::Shed;
            a.bytes = (c_.target - h + c_.chunk - 1) / c_.chunk * c_.chunk;
            return a;
        }
        if (h <= c_.high) { above_ = false; return a; }
        if (!above_) { above_ = true; above_since_ms_ = now_ms; }
        if (now_ms - above_since_ms_ < c_.reclaim_dwell_ms) return a;
        if (have_pressure_ && now_ms - pressure_ms_ < c_.quiet_after_pressure_ms) return a;
        if (have_reclaim_ && now_ms - reclaim_ms_ < c_.reclaim_step_gap_ms) return a;
        const uint64_t room = std::min<uint64_t>(std::min<uint64_t>(h - c_.target, c_.max_reclaim_step), can_reclaim);
        const uint64_t bytes = room / c_.chunk * c_.chunk;
        if (bytes == 0) return a;
        a.kind = VramAdvice::MayReclaim;
        a.bytes = bytes;
        return a;
    }
    void applied(uint64_t shed_bytes, uint64_t reclaimed_bytes, uint64_t now_ms) {
        if (shed_bytes) { have_pressure_ = true; pressure_ms_ = now_ms; above_ = false; }
        if (reclaimed_bytes) { have_reclaim_ = true; reclaim_ms_ = now_ms; }
    }
    /* Bytes that may be newly taken from the OS without the headroom going below low (0: no room). */
    uint64_t spare(const VramSnapshot& s) const {
        if (s.source == VramSnapshot::None || s.headroom_bytes <= c_.low) return 0;
        return (s.headroom_bytes - c_.low) / c_.chunk * c_.chunk;
    }
private:
    VramPolicyConfig c_{};
    bool above_ = false, have_pressure_ = false, have_reclaim_ = false;
    uint64_t above_since_ms_ = 0, pressure_ms_ = 0, reclaim_ms_ = 0;
};

class VramGuard {
public:
    /* True when the guard has a source. False: no driver query, or the query failed. Every call below is then a no-op returning None / 0. */
    bool init(const VramGuardConfig& in) {
        std::lock_guard<std::mutex> g(mu_);
        cfg_ = in;
        enabled_ = false;
        VramPolicyConfig pc;
        pc.low = cfg_.low_mib << 20;
        pc.high = cfg_.high_mib << 20;
        pc.target = cfg_.target_mib << 20;
        pc.chunk = cfg_.chunk_bytes ? cfg_.chunk_bytes : (2ull << 20);
        pc.max_reclaim_step = cfg_.max_reclaim_step_mib << 20;
        pc.reclaim_dwell_ms = cfg_.reclaim_dwell_ms;
        pc.reclaim_step_gap_ms = cfg_.reclaim_step_gap_ms;
        pc.quiet_after_pressure_ms = cfg_.quiet_after_pressure_ms;
        policy_.configure(pc);
        status_ = "driver";   // SW2 (B2 minor 4): a missing source is set below
        const VramSnapshot first = read();
        if (first.source == VramSnapshot::None) { status_ = "no source (the driver query failed)"; return false; }
        last_ = first;
        next_due_ms_.store(0, std::memory_order_relaxed);
        enabled_ = true;
        return true;
    }
    void shutdown() { std::lock_guard<std::mutex> g(mu_); enabled_ = false; }
    bool enabled() const { return enabled_; }
    VramAdvice poll(uint64_t can_reclaim = ~0ull) {   // hot path: one clock read until the period has passed
        if (!enabled_) return VramAdvice{};
        const uint64_t now = now_ms();
        if (now < next_due_ms_.load(std::memory_order_relaxed)) return VramAdvice{};
        std::lock_guard<std::mutex> g(mu_);
        if (now < next_due_ms_.load(std::memory_order_relaxed)) return VramAdvice{};
        next_due_ms_.store(now + cfg_.period_ms, std::memory_order_relaxed);
        last_ = read();
        return policy_.advise(last_, now, can_reclaim);
    }
    VramAdvice poll_now(uint64_t can_reclaim = ~0ull) {
        if (!enabled_) return VramAdvice{};
        std::lock_guard<std::mutex> g(mu_);
        const uint64_t now = now_ms();
        next_due_ms_.store(now + cfg_.period_ms, std::memory_order_relaxed);
        last_ = read();
        return policy_.advise(last_, now, can_reclaim);
    }
    uint64_t spare_for_growth() {   // one sample a call; bytes the KV may newly take (0: none)
        if (!enabled_) return 0;
        std::lock_guard<std::mutex> g(mu_);
        last_ = read();
        return policy_.spare(last_);
    }
    VramSnapshot sample() {
        if (!enabled_) return VramSnapshot{};
        std::lock_guard<std::mutex> g(mu_);
        last_ = read();
        return last_;
    }
    void report_applied(uint64_t shed_bytes, uint64_t reclaimed_bytes) {
        if (!enabled_) return;
        std::lock_guard<std::mutex> g(mu_);
        policy_.applied(shed_bytes, reclaimed_bytes, now_ms());
    }
    VramSnapshot last_snapshot() const { std::lock_guard<std::mutex> g(mu_); return last_; }
    const char* status() const { return status_; }
    uint64_t low_bytes() const { return policy_.config().low; }
    uint64_t target_bytes() const { return policy_.config().target; }
    uint64_t high_bytes() const { return policy_.config().high; }
private:
    uint64_t now_ms() const {
        if (cfg_.now_ms) return cfg_.now_ms(cfg_.clock_ctx);
        return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch()).count());
    }
    VramSnapshot read() {   // upstream vram_guard.cpp read(), the driver source only
        VramSnapshot s;
        size_t f = 0, t = 0;
        if (!(cfg_.driver_mem && cfg_.driver_mem(cfg_.driver_ctx, &f, &t) && t > 0)) return s;
        s.source = VramSnapshot::Driver;
        s.driver_free = f > t ? t : f;
        s.driver_total = t;
        s.budget_bytes = t;
        s.headroom_bytes = std::min<uint64_t>(s.driver_free, s.budget_bytes);
        s.used_bytes = s.budget_bytes - s.headroom_bytes;
        return s;
    }
    VramGuardConfig cfg_;
    VramPolicy policy_;
    std::atomic<bool> enabled_{false};   // SW2 (B2 minor 3): read without mu_
    const char* status_ = "not started";
    mutable std::mutex mu_;
    std::atomic<uint64_t> next_due_ms_{0};
    VramSnapshot last_;
};

/* The guard of the process (one card). The adapters read it through this call; it is not started until vram_guard_start succeeds. */
inline VramGuard& vram_guard() { static VramGuard g; return g; }

/* A number in lo..hi from a switch text; "" or NULL = -1 (unset). A bad text: one [one-fault] line, exit 2 (the one rule: env::bad). */
inline long long vram_num(const char* name, const char* txt, long long lo, long long hi) {
    if (txt == nullptr || *txt == '\0') return -1;
    long long v = 0;
    const char* p = txt;
    for (; *p >= '0' && *p <= '9' && p - txt < 9; ++p) v = v * 10 + (*p - '0');
    if (*p != '\0' || v < lo || v > hi) {
        char w[96];
        std::snprintf(w, sizeof w, "a number from %lld to %lld", lo, hi);
        env::bad(name, txt, w);
    }
    return v;
}

/* The one start call of an engine. The adapter gives its name (for the STATE line only), the device and its driver query.
 * STRATA_ONE_VRAM_GUARD unset: returns 0, nothing is read or printed (the parent path, byte-equal). "0": returns 0, STATE vram_guard on=0.
 * "1": the guard starts; returns 1 when it has a source, 0 when it has none (STATE status says why; the engine runs as before). */
inline int vram_guard_start(const char* engine, int device, VramDriverMemFn mem, void* ctx) {
    const char* on = env::one("STRATA_ONE_VRAM_GUARD");
    const char* lo_t = env::one("STRATA_ONE_VRAM_LOW_MIB");
    const char* hi_t = env::one("STRATA_ONE_VRAM_HIGH_MIB");
    const long long lo = vram_num("STRATA_ONE_VRAM_LOW_MIB", lo_t, 64, 4096);
    const long long hi = vram_num("STRATA_ONE_VRAM_HIGH_MIB", hi_t, 128, 8192);
    if (on != nullptr && !((on[0] == '0' || on[0] == '1') && on[1] == '\0')) env::bad("STRATA_ONE_VRAM_GUARD", on, "0 or 1");
    VramGuardConfig c;
    c.device = device;
    c.driver_mem = mem;
    c.driver_ctx = ctx;
    // U-ADAPT-CORE: the values of the guard are data rows of the pair file; a row that is not there reads 0. The user switches below win over the band rows.
    c.low_mib = (uint64_t) one_row("pair.vram_guard.low_mib");
    c.target_mib = (uint64_t) one_row("pair.vram_guard.target_mib");
    c.high_mib = (uint64_t) one_row("pair.vram_guard.high_mib");
    c.max_reclaim_step_mib = (uint64_t) one_row("pair.vram_guard.max_reclaim_step_mib");
    c.period_ms = (uint32_t) one_row("pair.vram_guard.period_ms");
    c.reclaim_dwell_ms = (uint32_t) one_row("pair.vram_guard.reclaim_dwell_ms");
    c.reclaim_step_gap_ms = (uint32_t) one_row("pair.vram_guard.reclaim_step_gap_ms");
    c.quiet_after_pressure_ms = (uint32_t) one_row("pair.vram_guard.quiet_after_pressure_ms");
    if (lo >= 0) c.low_mib = (uint64_t) lo;
    if (hi >= 0) c.high_mib = (uint64_t) hi;
    if (on != nullptr && on[0] == '1' && c.low_mib >= c.high_mib) {   // a guard that is off needs no band
        char w[160];
        std::snprintf(w, sizeof w, "LOW %llu MiB is not below HIGH %llu MiB (the rows pair.vram_guard.low_mib and high_mib, or the two switches)", (unsigned long long) c.low_mib, (unsigned long long) c.high_mib);
        env::stop("STRATA_ONE_VRAM_LOW_MIB", w);
    }
    if (lo >= 0 || hi >= 0) c.target_mib = 0;   // the policy takes the middle of the band
    if (on == nullptr) return 0;
    strata_one_state_str("vram_guard", "via", "one");
    strata_one_state_str("vram_guard", "engine", engine != nullptr ? engine : "?");
    strata_one_state_num("vram_guard", "on", on[0] == '1');
    if (on[0] != '1') return 0;
    const int ok = vram_guard().init(c) ? 1 : 0;
    strata_one_state_str("vram_guard", "status", vram_guard().status());
    strata_one_state_num("vram_guard", "low_mib", (long long) (vram_guard().low_bytes() >> 20));
    strata_one_state_num("vram_guard", "high_mib", (long long) (vram_guard().high_bytes() >> 20));
    return ok;
}

}  // namespace strata::one::vg
#endif /* STRATA_ONE_VRAM_GUARD_HPP */
