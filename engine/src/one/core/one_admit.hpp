/* core/one_admit.hpp - one/core: the ONE admit of the ONE ENGINE (step E2, unit ADMIT, 10 Dec 2026). Host code only (C++17).
 * Design: desk/qwen4/plan/e1/ONE-PAGE-CORE-DESIGN.md section 2 (part ADMIT) and section 6 (row ADMIT). Texts of the desk check: desk/qwen4/plan/e1/C8.md:65-67, :77, :81, :88.
 * Holds no engine type, no model name, no model constant and no PC constant. It reads no memory: each size is an argument.
 *
 * What it is: the rule that answers one question for a request: "admit it, or refuse it with HTTP 503". It calls the core rules that exist and makes no copy of them:
 *   one_reserve_bytes   (one_place.hpp)  the card reserve for the slots after the request (B0-59: the rows are read at each call)
 *   one_plan::plan_reserve_rise (one_place.hpp)  the card rule; it counts the cold slabs that the engine demotes before it allocates
 *   one_plan::arena_admit (one_place.hpp)  the RAM rule (the OS reserve and the pinned cap)
 * The caller (the core loop) acts on the answer: admitted = demote n_demote slabs, then allocate; not admitted = send the 503 and go on with the active slots.
 *
 * Lifted (the old files stay as they are in this unit; a lifted body keeps its behavior):
 *   Refuse, AdmitIn, AdmitOut, refuse_json, admit_request, post_admit_oom  = qwen4/qwen4_sched_batch.hpp:393-488 (the admit rule of the Qwen4 scheduler)
 *   the call of the reserve  = qwen4/qwen4_moe_place.cuh:88-91 (qwen4_reserve_bytes: a 4-line wrapper; the call of one_reserve_bytes is direct here)
 *   reach_asked, prompt_refusal  = inkling2/ink_backend.h:54-61 (the reach of the card and the refusal text of a prompt that does not fit)
 * Changed by this unit (each change has a test in tests/one/e2/ADMIT.sh):
 *   1. The plan value (C8:67, row Q6 of C8:38). In a gate job the admit takes the plan value as an argument and not a free-memory read: AdmitIn.plan_free_b.
 *      The data row pair.admit.free_src (text "live" or "plan"; no row = "live" = the old behavior) picks the value (free_value).
 *   2. A grow that is a little short is not refused (C8:88). AdmitIn.grow_min_pool_b is the pool bytes of the smallest grow that the caller can use (the minimum of the
 *      clamp of core/one_session_mem.hpp, in bytes). A grow with a short pool room and a minimum that fits is admitted, with AdmitOut.clamped and AdmitOut.grant_pool_b.
 *      The caller gives the room to the clamp (the cell grid is the clamp's work, not this file's). No minimum (-1) = the old rule.
 *   3. The size class floor (C8:65): class_floor.
 * Not lifted: qwen4/qwen4_sched_batch.hpp:489-492 (the heading and the comment of the step loop: that is the step of the family port, unit PORT).
 */
#ifndef STRATA_ONE_ADMIT_HPP
#define STRATA_ONE_ADMIT_HPP

#include <algorithm>
#include <atomic>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <string>
#include <tuple>
#include <vector>

#include "one_place.hpp"   /* one_reserve_bytes, one_plan::plan_reserve_rise, one_plan::arena_admit, one_place_fault_row; it includes one_calib.hpp and one_state.hpp (strata_one_fault) */

namespace one_admit {

enum class Refuse { kNone = 0, kVram = 1, kRam = 2 };
inline const char* refuse_reason_text(Refuse r) { return r == Refuse::kVram ? "vram_reserve_short" : (r == Refuse::kRam ? "ram_cap_short" : "none"); }

/* What the engine knows now and what the request needs. All sizes in bytes. The engine reads the card; this file does not. */
struct AdmitIn {
    const strata_oc_facts* facts = nullptr;   /* m.* / pc.* / pair.* (the B0-59 reserve rows, and the row pair.admit.free_src) */
    int active_slots = 0;                     /* the slots that run now */
    int64_t max_active_ctx = 0;               /* the highest context of an active slot (tokens) */
    int64_t c_alloc = 0;                      /* the card KV tokens of a slot now */
    int s_cap = 0;                            /* the card slots of the engine (0 = none) */
    bool grow = false;                        /* the request is a slot that grows past its admitted context (no new slot) */
    int64_t req_ctx = 0;                      /* the context that the request will reach (prompt + max new tokens) */
    int64_t need_vram_b = 0;                  /* the card bytes that the request allocates (KV blocks, state, scratch); it holds need_pool_b */
    int64_t need_ram_b = 0;                   /* the RAM bytes that the request allocates (0 = none) */
    bool need_pin = false;                    /* the RAM bytes are pinned */
    int64_t pool_free_b = -1;                 /* the KV pool room that no active slot and no waiting request holds. -1: no pool check */
    int64_t need_pool_b = 0;                  /* the pool bytes that all blocks of the request take */
    int64_t v_clean_b = 0;                    /* the clean card budget now (one_plan::ReserveState) */
    int64_t free_b = 0;                       /* the free VRAM now (the live read of the engine) */
    int64_t plan_free_b = -1;                 /* the free VRAM of the plan (a gate job). -1: no plan value */
    int64_t grow_min_pool_b = -1;             /* a grow: the pool bytes of the smallest grow that the caller can use. -1: no clamp */
    int64_t g_swap_b = 0, step_move_b = 0;
    std::vector<one_plan::SlabIn> slabs;      /* every slab, coldest first */
    int64_t ram_avail_b = 0;                  /* MemAvailable now */
    int64_t owner_min_ram_b = 0;              /* owner.min_avail_ram_gb: the RAM that the owner keeps */
    int64_t pin_ledger_b = 0, pin_cap_b = 0;  /* the pinned bytes now and the cap of all levers */
    FILE* log = nullptr;
};
struct AdmitOut {
    bool admitted = false;
    int rc = 0;                // -1: a bad data row (a [one-fault] line was written; the caller exits 2)
    int http = 200;            // 200, 503 or 500 (rc -1)
    Refuse why = Refuse::kNone;
    int64_t reserve_b = 0;     // reserve_b(S_new, C_new)
    int64_t free_b = 0, need_b = 0;
    int n_demote = 0;          // the coldest resident slabs that the engine demotes BEFORE it allocates
    int active = 0;
    bool clamped = false;      // a grow that the pool room cannot hold in full: admitted for the room that is left
    int64_t grant_pool_b = -1; // clamped: the pool bytes that the caller may take (the input of the clamp of core/one_session_mem.hpp)
    std::string json;          // the body of the HTTP 503 (empty when admitted)
};
inline std::string refuse_json(Refuse why, int64_t free_b, int64_t need_b, int64_t reserve_b, int active) {
    char b[512];
    std::snprintf(b, sizeof b,
                  "{\"error\":{\"type\":\"capacity_refused\",\"code\":\"refuse_when_short\",\"reason\":\"%s\",\"free_mib\":%lld,\"need_mib\":%lld,\"reserve_mib\":%lld,\"active_slots\":%d}}",
                  refuse_reason_text(why), (long long) (free_b >> 20), (long long) (need_b >> 20), (long long) (reserve_b >> 20), active);
    return b;
}

/* The free VRAM that the admit uses. The data row pair.admit.free_src: "live" (no row = "live": the old behavior) = live_b, the read of the engine;
 * "plan" = plan_b, the plan value of a gate job (the free memory of the moment is then not an input: two runs of one job place the same way).
 * 0: the value is in *out. -1: the row text is bad, or "plan" with no plan value: one [one-fault] line to `log`, the caller exits 2. */
inline int free_value(const strata_oc_facts* f, int64_t live_b, int64_t plan_b, int64_t* out, FILE* log) {
    const char* v = f != nullptr ? strata_oc_get(f, "pair.admit.free_src") : nullptr;
    if (v == nullptr || std::strcmp(v, "live") == 0) { *out = live_b; return 0; }
    if (std::strcmp(v, "plan") == 0 && plan_b >= 0) { *out = plan_b; return 0; }
    one_place_fault_row(log, "pair.admit.free_src");
    return -1;
}

/* The rule. It reads the rows, it changes nothing: no allocation, no slot touched, no state of the pool.
 * 0. The pool room: need_pool_b (all blocks of the request) must fit pool_free_b. A grow that is short, with a minimum (grow_min_pool_b) that fits, is admitted for the room (C8:88).
 *    The card bytes of a clamped grow are need_vram_b less the pool bytes that are not granted (need_pool_b is a part of need_vram_b: the KV blocks).
 * 1. The reserve for the slots after the request: one_reserve_bytes (B0-59: the rows are read at each call).
 * 2. The card: plan_reserve_rise with step_inc_b = the card bytes. It demotes the cold slabs one by one; short = refused.
 * 3. The RAM: arena_admit (the OS reserve and the pinned cap rule) and the floor of the owner (MemAvailable - need >= owner.min_avail_ram_gb). */
inline AdmitOut admit_request(const AdmitIn& in) {
    AdmitOut o;
    o.active = in.active_slots;
    const int s_new = in.active_slots + (in.grow ? 0 : 1);
    const int64_t c_new = std::max<int64_t>(in.max_active_ctx, in.req_ctx);
    long long rb = 0;
    const char* src = nullptr;
    FILE* log = in.log != nullptr ? in.log : stderr;
    if (one_reserve_bytes(in.facts, s_new, c_new, in.c_alloc, 0, 0, 0, in.s_cap, &rb, &src, log) < 0) { o.rc = -1; o.http = 500; return o; }
    o.reserve_b = rb;
    int64_t free_b = 0;
    if (free_value(in.facts, in.free_b, in.plan_free_b, &free_b, log) < 0) { o.rc = -1; o.http = 500; return o; }
    o.free_b = free_b;
    int64_t need_vram_b = in.need_vram_b;
    if (in.pool_free_b >= 0 && in.need_pool_b > in.pool_free_b) {
        if (in.grow && in.grow_min_pool_b >= 0 && in.grow_min_pool_b <= in.pool_free_b) {   /* a grow a little short: not refused (C8:88) */
            o.clamped = true;
            o.grant_pool_b = in.pool_free_b;
            need_vram_b = std::max<int64_t>(0, in.need_vram_b - (in.need_pool_b - in.pool_free_b));
        } else {
            o.why = Refuse::kVram; o.http = 503; o.free_b = in.pool_free_b;   /* the pool is card memory: the reason of the design is vram_reserve_short */
            o.need_b = in.need_pool_b;
            o.json = refuse_json(o.why, in.pool_free_b, in.need_pool_b, rb, in.active_slots);
            return o;
        }
    }
    one_plan::ReserveState rs;
    rs.v_clean_b = in.v_clean_b; rs.free_b = free_b; rs.reserve_b = rb; rs.step_inc_b = need_vram_b;
    rs.g_swap_b = in.g_swap_b; rs.step_move_b = in.step_move_b; rs.slabs = in.slabs;
    const one_plan::ReserveOut ro = one_plan::plan_reserve_rise(rs);
    o.n_demote = ro.n_demote;
    if (ro.short_) {
        o.why = Refuse::kVram; o.http = 503; o.need_b = need_vram_b; o.clamped = false; o.grant_pool_b = -1;
        o.json = refuse_json(o.why, free_b, o.need_b, rb, in.active_slots);
        return o;
    }
    if (in.need_ram_b > 0) {
        const one_plan::Verdict v = one_plan::arena_admit(in.need_pin, in.need_ram_b, in.ram_avail_b, in.pin_ledger_b, in.pin_cap_b, in.facts);
        const bool owner_ok = in.ram_avail_b <= 0 || in.ram_avail_b - in.need_ram_b >= in.owner_min_ram_b;
        if (!v.ok || !owner_ok) {
            o.why = Refuse::kRam; o.http = 503; o.need_b = in.need_ram_b; o.clamped = false; o.grant_pool_b = -1;
            o.json = refuse_json(o.why, in.ram_avail_b, o.need_b, rb, in.active_slots);
            return o;
        }
    }
    o.admitted = true;
    return o;
}

/* An admitted request that still gets a CUDA OOM: the rule failed. [one-fault] and rc 2 (STRATA_ONE_STRICT or not: the design makes it a fault). The caller exits with the rc. */
inline int post_admit_oom(const char* where, const char* cuda_error, FILE* log) {
    std::string w = std::string("an admitted request ran out of card memory in ") + (where != nullptr ? where : "?") + ": " + (cuda_error != nullptr ? cuda_error : "?") +
                    " (the refuse-when-short rule should have sent HTTP 503 before the allocation)";
    strata_one_fault(log != nullptr ? log : stderr, "ONE_ADMIT", w.c_str());
    return 2;
}

/* The reach of the card is asked only when the K/V is in virtual memory (pool on), the offload is off and no position is on the host. Else 0 = no limit.
 * (lifted from inkling2/ink_backend.h:54: kv_reach_asked) */
inline bool reach_asked(bool kv_vmm, int kv_offload_mode, int kv_host_ctx) { return kv_vmm && kv_offload_mode < 0 && kv_host_ctx <= 0; }
/* A prompt at or above the reach that the card holds now is refused at the start with this text. reach <= 0 = no limit = never refused.
 * (lifted from inkling2/ink_backend.h:56-61: kv_prompt_refusal) */
inline bool prompt_refusal(int prompt_len, int reach, std::string& err) {
    if (reach <= 0 || prompt_len < reach) return false;
    err = "prompt of " + std::to_string(prompt_len) + " tokens does not fit: this card holds " + std::to_string(reach) + " tokens of context right now (the video memory that is free "
          "has shrunk since the start; close the other program that uses the card, use --kv-offload auto to keep the rest in host RAM, or start with a smaller --max-context)";
    return true;
}

/* The size class floor of the pool start (C8:65, row D3 of the Strata delta). A class is the bytes of a body with its two codes. A swap needs equal bytes and equal codes,
 * so a class with no resident body is never swapped (it is only evicted). One pass over the pool slots at the start. Returns the number of classes with no resident;
 * one line to `log` for each (log may be NULL). The pool start (the adapter) decides what the line means; this rule makes no verdict. */
struct ClassRow {
    uint32_t body_bytes;
    int gu_code, dn_code;
    bool resident;
};
inline int class_floor(const ClassRow* rows, size_t n, FILE* log) {
    std::map<std::tuple<uint32_t, int, int>, bool> has;
    for (size_t i = 0; i < n; ++i) {
        bool& h = has[std::make_tuple(rows[i].body_bytes, rows[i].gu_code, rows[i].dn_code)];
        h = h || rows[i].resident;
    }
    int miss = 0;
    for (const auto& kv : has) {
        if (kv.second) continue;
        ++miss;
        if (log != nullptr) std::fprintf(log, "[one-core] pool: size class bytes=%u gu=%d dn=%d has no resident body\n", (unsigned) std::get<0>(kv.first), std::get<1>(kv.first), std::get<2>(kv.first));
    }
    return miss;
}

/* ---- H7-3 & U-B3a-4g/4h: pure reserve-fall & margin rules shared across families. */
inline int64_t margin_rule(int64_t site_floor_b, int64_t row_b, bool row_is_data) {
    if (row_b > 0 && row_is_data) return row_b;
    return std::max<int64_t>(site_floor_b, row_b);
}
inline int64_t v_clean_b(int64_t v_t1_b, int64_t slab_res_now_b, int64_t slab_res_t1_b, int64_t delta_kv_b, int64_t lent_b) {
    return v_t1_b - (slab_res_now_b - slab_res_t1_b) - delta_kv_b + lent_b;
}
using one_plan::fall_plan;
using one_plan::session_ctx;
using one_plan::release_due;
using one_plan::more_promotes;
using one_plan::fall_trace_tail;

/* ---- Core active-work tracker and live reserve row (U-B3a-4e/4g, moved from ink_e2.h). */
struct WorkTracker {
    std::vector<uint8_t> on;
    std::function<void(int)> on_admit;
    int last_admit_n = 0;

    int count() const noexcept {
        int n = 0;
        for (const uint8_t c : on) n += c ? 1 : 0;
        return n > 1 ? n : 1;
    }
    bool is_on(int slot) const noexcept {
        return slot >= 0 && static_cast<size_t>(slot) < on.size() && on[static_cast<size_t>(slot)] != 0;
    }
    void set(int slot, bool active) {
        if (slot < 0 || slot >= 65536) return;
        if (static_cast<size_t>(slot) >= on.size()) on.resize(static_cast<size_t>(slot) + 1u, 0);
        const bool prev = (on[static_cast<size_t>(slot)] != 0);
        if (prev == active) return;
        on[static_cast<size_t>(slot)] = active ? 1u : 0u;
        if (!active) return;   // request end clears flag only (no hook call between requests)
        const int n_now = count();
        const int n_eval = std::max(n_now, last_admit_n);
        last_admit_n = n_now;
        if (on_admit) on_admit(n_eval);
    }
    void reset() {
        on.clear();
        on_admit = nullptr;
        last_admit_n = 0;
    }
};
inline WorkTracker& work_tracker() {
    static WorkTracker t;
    return t;
}
inline int work_load_n(int card_slots) noexcept { return card_slots < 1 ? 1 : card_slots; }

struct WorkLiveState {
    std::atomic<int> n_active{1};
    std::atomic<long long> c_max{0};
    std::atomic<long long> c_alloc{0};
    std::atomic<int> i_t1{0}, i_grow{0}, i_swap{0};
    std::atomic<int> s_cap{0};
};
inline WorkLiveState& work_live_state() {
    static WorkLiveState l;
    return l;
}
inline void reset_work_live_state() noexcept {
    auto& l = work_live_state();
    l.n_active.store(1);
    l.c_max.store(0);
    l.c_alloc.store(0);
    l.i_t1.store(0);
    l.i_grow.store(0);
    l.i_swap.store(0);
    l.s_cap.store(0);
}
struct WorkReserveRow {
    int64_t row_b = 0;
    bool is_data = false;
    bool dyn = false;
};
inline WorkReserveRow work_reserve_row(const strata_oc_facts* f, const WorkLiveState& l,
                                       int64_t fallback_floor_b, bool allow_dyn = true) {
    WorkReserveRow r;
    if (allow_dyn && f != nullptr) {
        long long b = 0;
        const char* src = nullptr;
        const int rc = one_reserve_bytes(f, l.n_active.load(), l.c_max.load(), l.c_alloc.load(),
                                         l.i_t1.load(), l.i_grow.load(), l.i_swap.load(), l.s_cap.load(),
                                         &b, &src, stderr);
        if (rc < 0) { strata_one_fatal_exit(2); std::exit(2); }
        if (rc == 0 && src != nullptr && std::strcmp(src, "auto:pair.reserve.dyn") == 0) {
            r.row_b = static_cast<int64_t>(b);
            r.is_data = true;
            r.dyn = true;
            return r;
        }
    }
    r.row_b = fallback_floor_b;
    return r;
}

}  /* namespace one_admit */
#endif  /* STRATA_ONE_ADMIT_HPP */
