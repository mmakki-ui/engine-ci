/* core/one_lane.hpp - the consolidated CPU lane, WP6F fold (29 Nov 2026). ASD-STE100. Owner: WP6. Compiles as C (the frozen part) and as C++17.
 * The first 20 lines after the guard are the frozen interface of FABLE-CONSOLIDATION-BUILD-PLAN.md 2.1 (core/one_lane.hpp of WP0, unchanged).
 * The body: the DeepSeek pool (one_lane_pool.hpp), the DeepSeek job plan (one_lane_jobs.hpp), the ONE expert job, the ticket form of one_lane_submit / one_lane_wait,
 * the fixed reduce order, the auto rule (the route is in one_place.hpp), the thread rule, the STATE line, and lane::on() (the ONE reader of the switch STRATA_ONE_LANE).
 * The expert job (FABLE-CPU-FOLD.md sections 1.1 and 1.2): for each x row one prep of x; the gate/up round (rows of gate and up, the activation row, the prep of h in bands);
 * the down round. Each output element is the whole sum of ONE job (no output bit depends on the thread count or on the order of the jobs); the reduce over slots runs in ascending slot order.
 * A format is a row of data (kernels/cpu/one_cpu_kernels.hpp). The job holds no format name. */
#ifndef STRATA_ONE_LANE_HPP
#define STRATA_ONE_LANE_HPP
#include <stddef.h>
#include <stdio.h>
/* LaneJob, one_lane_submit and one_lane_wait: FABLE-ARCH-EXPERT-PLACEMENT.md section 3.4 (lines 185-194).
 * The ticket is an opaque 64-bit value. */
typedef long long one_lane_ticket;
struct one_lane_job;     /* LaneJob: layer, n_groups, Group{expert, fmt, views, n picks, rows[]}, x, y */
#ifdef __cplusplus
extern "C" {
#endif
one_lane_ticket one_lane_submit(const struct one_lane_job* job);
void            one_lane_wait(one_lane_ticket t);
#ifdef __cplusplus
}
#endif

#ifdef __cplusplus
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#ifndef _WIN32
#include <unistd.h>   // WP6e: before one_place.hpp: one_state.hpp (WP2, line 334) declares `extern char** environ;` with C++ linkage, which conflicts with unistd.h when unistd.h comes later (REPORTED to WP2)
#endif
#include <cmath>
#include "one_facts.hpp"   // U-DS-LANE-CFG: tune_rows reads the pair facts
#include "one_place.hpp"   // WP6e: the ONE route function (one_route_time_ms, OnePairRates); one_place.hpp never includes this file
#if !defined(_WIN32) && defined(__has_include)
#if __has_include("strata/kernels/cpu/cgroup_cpu.hpp")
#include "strata/kernels/cpu/cgroup_cpu.hpp"   // B4: the container quota (probe::container_quota); a build without the include path has quota 0
#endif
#endif
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

#include "kernels/cpu/one_act.hpp"
#include "kernels/cpu/one_cpu_kernels.hpp"
#include "one_lane_env.hpp"
#include "one_lane_pin.hpp"
#include "one_lane_pool.hpp"   // pool::Pool (the DeepSeek ticket pool, moved)
#include "one_lane_jobs.hpp"   // jobs::plan, tail_rows, drop_lpe (moved)
#include "../trace/one_trace_lane.hpp"   // CORE-LANE-STREAM: strata::lanetrace::Call (LC) in serve_ring

/* One expert of a layer visit: its picks (rows of x), its shape and its matrix views.
 * fmt / fmt_dn: the format ids of the gate and up matrices and of the down matrix. n picks; rows[i] = the row of x of pick i. A pick i of group g has the global pick index
 * (sum of n of the groups before g) + i. units = the rows of gate and up (the width of the activation); hid = the rows of down (the width of the output) and the values of one row of gate or up.
 * nh parts (1 to 4): part X holds the rows [X units / nh, (X + 1) units / nh) of gate and up, and the rows [X hid / nh, (X + 1) hid / nh) of down; each view is relative to its part.
 * act_kind 0: swiglu_clamp(gate, up, lim). act_kind 1: situ(gate, up, cap_g, cap_u). post_f16 (optional, units values): the activation of unit u is multiplied by 1 / f16(post_f16[u]).
 * rb_gu / rb_dn: the rows of one job of the gate/up round and of the down round (data of the pair / of the engine). */
struct one_lane_group {
    int expert, fmt, fmt_dn;
    int n;
    const int* rows;
    int units, hid, nh;
    one_mat gate[4], up[4], down[4];
    int act_kind;
    float lim, cap_g, cap_u;
    const uint8_t* post_f16;
    int rb_gu, rb_dn;
};
/* y: the output of pick p is y + p * hid. yp (optional, last member: a missing value is 0): the output of pick p is yp[p] (the engine owns the slots). */
struct one_lane_job { int layer; int n_groups; const one_lane_group* groups; const float* x; int x_stride; float* y; float* const* yp; };

namespace strata::one::lane {

/* ---------------------------------------------------------------- the switch: ONE reader (FABLE-CPU-FOLD.md section 1.4)
 * STRATA_ONE_LANE: unset = off (the parent path), 0 = off, 1 = on, auto = the verdict of the auto rule (set_auto_verdict; no verdict = off).
 * The old names (INK_CPUK, DS4_LANE_*) are alias rows of the overlay: they reach this reader through env(). The value is read once. */
inline std::atomic<int>& on_state() { static std::atomic<int> s{-2}; return s; }   /* -2 not read, 0 off, 1 on */
inline std::atomic<int>& auto_verdict() { static std::atomic<int> s{0}; return s; }   /* the verdict of the auto rule: 1 on, 0 off or no verdict */
inline int read_switch() {
    const char* s = env("STRATA_ONE_LANE");
    if (s == nullptr || *s == '\0') return 0;
    if (std::strcmp(s, "1") == 0) return 1;
    if (std::strcmp(s, "auto") == 0) return auto_verdict().load() == 1 ? 1 : 0;
    return 0;
}
inline bool on() {
    int v = on_state().load(std::memory_order_relaxed);
    if (v == -2) {
        v = read_switch();
        on_state().store(v, std::memory_order_relaxed);
    }
    return v == 1;
}
inline void set_auto_verdict(int on_) { auto_verdict().store(on_ == 1 ? 1 : 0); on_state().store(-2); }   /* the adapter calls it before the first on() */
inline void on_reset() { on_state().store(-2); }                                                          /* tests */

/* ---------------------------------------------------------------- the job plan (DeepSeek lane::plan, one call a phase) */
struct Plan { std::vector<jobs::Job> gu, dn; int picks = 0; };

/* ---------------------------------------------------------------- the fixed reduce (ascending slot, as det_reduce_slots_f32 of CPUK v3) */
inline void reduce_slots(const float* const* slot_y, const float* slot_w, int n_slots, int cols, float* out) {
    for (int d = 0; d < cols; ++d) {
        float acc = 0.0f;
        for (int k = 0; k < n_slots; ++k)
            if (slot_y[k]) acc += slot_y[k][d] * slot_w[k];   /* build with -ffp-contract=off (no fused multiply-add): the same bits on each build */
        out[d] = acc;
    }
}
/* FNV-1a over the bit patterns: the answer hash of a repeat gate row */
inline unsigned long long hash_bits(const float* p, size_t n, unsigned long long h = 1469598103934665603ULL) {
    for (size_t i = 0; i < n; ++i) {
        uint32_t u;
        std::memcpy(&u, p + i, 4);
        for (int b = 0; b < 4; ++b) { h ^= (u >> (8 * b)) & 0xffu; h *= 1099511628211ULL; }
    }
    return h;
}

/* ---------------------------------------------------------------- the per-call counter (U10a2, ruling (e) of FABLE-RULING-5DEC-ESC.md)
 * STRATA_ONE_LANE_PROF: unset, empty or "0" = off (the parent: no clock read, no line). "1" = on. Any other value = exit 2 (apply_common). The old name of an engine has an alias row (a map that gives it 0 or 1 only).
 * One call = one submit and the wait of its ticket. The counter sums, for each call: the entries (groups) and the picks, the prep of x (in submit), the gate/up span (the end of the
 * prep to the end of the gate/up round: it holds the time that the caller spends beside the lane), the h quantization (the non-early form), the down round, and the time
 * inside wait(). The early form (STRATA_ONE_LANE_DOWN_EARLY=1) has one round: its time is in the gate/up field and the down field is 0.
 * One line to stderr at each 1000th call and one line at the end of the process (state_at_exit), under the tag "[one-lane] PROF". The counter is read and written by the
 * thread that calls submit and wait; it holds no atomic. */
struct Prof {
    bool on = false;
    long long calls = 0, entries = 0, picks = 0, printed = 0;
    double prep = 0, gu = 0, hq = 0, dn = 0, wait = 0;       /* sums in ms of the finished calls */
    double c_prep = 0, c_gu0 = 0;                            /* the open call: the prep time, the clock at the end of submit */
    int c_entries = 0, c_picks = 0;
    static double now_ms() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
    static bool read_on(const char* s) { return s != nullptr && std::strcmp(s, "1") == 0; }
    /* one line (the form of the parent line of the old engine); returns the characters written, 0 = nothing (off, no call, or already printed) */
    int line(FILE* f, const char* engine) {
        if (!on || calls == 0 || printed == calls || f == nullptr) return 0;
        printed = calls;
        const double n = (double) calls;
        return std::fprintf(f, "[one-lane] PROF {\"engine\":\"%s\",\"via\":\"one\",\"calls\":%lld,\"entries_call\":%.2f,\"picks_call\":%.2f,\"prep_ms\":%.3f,\"gu_ms\":%.3f,"
                            "\"hquant_ms\":%.3f,\"down_ms\":%.3f,\"wait_ms\":%.3f}\n",
                            engine != nullptr ? engine : "", calls, (double) entries / n, (double) picks / n, prep / n, gu / n, hq / n, dn / n, wait / n);
    }
};

inline const char*& prof_eng() { static const char* e = ""; return e; }   /* the engine name of the PROF line (state_at_exit sets it) */

/* ---------------------------------------------------------------- the lane object */
class Lane {
public:
    Prof prof;   /* U10a2: the per-call counter; prof.on is read once at the build of the lane */
public:
    static constexpr int kMaxN = 16;   /* LANEFIX F2: the size of the arrays (16 = kWin, the DeepSeek entry). A row with max_n 0 still gets pieces of 8 (Inkling2 unchanged) */
    explicit Lane(int workers, const std::vector<int>& cpus = {}, int spin_us = pool::lane_spin_default()) : pool_(workers, cpus, spin_us), threads_(workers + 1) {
        overlap_ = env_int("STRATA_ONE_LANE_OVERLAP", -1);   /* the core name (the overlay gives an alias value too) */
        early_ = env_int("STRATA_ONE_LANE_DOWN_EARLY", 0) == 1;   /* L2: the down rows of an expert start when its gate/up rows are done (the DeepSeek DEP round, DS4_DOWN_EARLY) */
        prof.on = Prof::read_on(env("STRATA_ONE_LANE_PROF"));   /* U10a2: unset = off = the parent path */
    }
    int threads() const { return threads_; }
    /* > 0 a ticket; 0 an empty job; -1 refused (a format is not registered, or the groups do not agree on their shape) */
    one_lane_ticket submit(const one_lane_job& job) {
        if (pending_ > 0) wait(pending_);
        if (job.n_groups <= 0 || job.groups == nullptr) return 0;
        const one_lane_group& g0 = job.groups[0];
        units_ = g0.units; hid_ = g0.hid; nh_ = g0.nh;
        if (nh_ < 1 || nh_ > 4 || units_ <= 0 || hid_ <= 0 || units_ % nh_ != 0 || hid_ % nh_ != 0 || g0.rb_gu <= 0 || g0.rb_dn <= 0) return -1;
        upp_ = units_ / nh_; hpp_ = hid_ / nh_;
        fg_.assign((size_t) job.n_groups, nullptr); fd_.assign((size_t) job.n_groups, nullptr);
        int picks = 0;
        for (int g = 0; g < job.n_groups; ++g) {
            const one_lane_group& G = job.groups[g];
            fg_[(size_t) g] = find_fmt(G.fmt); fd_[(size_t) g] = find_fmt(G.fmt_dn);
            if (fg_[(size_t) g] == nullptr || fd_[(size_t) g] == nullptr || fd_[(size_t) g]->rows == nullptr) return -1;
            if (fg_[(size_t) g]->rows == nullptr && fg_[(size_t) g]->gu_fused == nullptr) return -1;
            if (G.units != units_ || G.hid != hid_ || G.nh != nh_ || G.n <= 0 || G.rows == nullptr) return -1;
            picks += G.n;
        }
        job_ = job;
        const int tail = jobs::tail_rows();
        plan_.picks = picks;
        jobs::plan(plan_.gu, job.n_groups * nh_, upp_, g0.rb_gu, tail, threads_);
        jobs::plan(plan_.dn, job.n_groups * nh_, hpp_, g0.rb_dn, tail, threads_);
        const size_t np = (size_t) picks;
        pick_g_.resize(np); pick0_.resize((size_t) job.n_groups);
        xptr_.resize(np); xslot_.assign(np, -1); aptr_.resize(np); yptr_.resize(np); asptr_.assign(np, nullptr);
        act_.assign(np * (size_t) units_, 0.0f);
        slot_x_.clear(); slot_fmt_.clear();
        size_t xs_bytes = 0, as_bytes = 0;
        for (int g = 0; g < job.n_groups; ++g) {
            const one_cpu_fmt* f = fg_[(size_t) g]; const one_cpu_fmt* d = fd_[(size_t) g];
            if (f->prep != nullptr && f->act_bytes != nullptr) xs_bytes = std::max(xs_bytes, f->act_bytes(f, hid_));
            if (d->prep != nullptr && d->act_bytes != nullptr) as_bytes = std::max(as_bytes, d->act_bytes(d, units_));
        }
        xs_stride_ = (xs_bytes + 63) & ~(size_t) 63; as_stride_ = (as_bytes + 63) & ~(size_t) 63;
        for (int g = 0, p = 0; g < job.n_groups; ++g) {
            const one_lane_group& G = job.groups[g];
            pick0_[(size_t) g] = p;
            for (int i = 0; i < G.n; ++i, ++p) {
                pick_g_[(size_t) p] = g;
                xptr_[(size_t) p] = job.x + (size_t) G.rows[i] * (size_t) job.x_stride;
                aptr_[(size_t) p] = act_.data() + (size_t) p * (size_t) units_;
                yptr_[(size_t) p] = job.yp != nullptr ? job.yp[p] : job.y + (size_t) p * (size_t) hid_;
                if (fg_[(size_t) g]->prep != nullptr) {   /* one prepared input for each x row (the same pointer and the same format) */
                    int s = -1;
                    for (size_t q = 0; q < slot_x_.size(); ++q)
                        if (slot_x_[q] == xptr_[(size_t) p] && slot_fmt_[q] == G.fmt) { s = (int) q; break; }
                    if (s < 0) { s = (int) slot_x_.size(); slot_x_.push_back(xptr_[(size_t) p]); slot_fmt_.push_back(G.fmt); }
                    xslot_[(size_t) p] = s;
                }
            }
        }
        xs_buf_.assign(slot_x_.size() * xs_stride_ + 64, 0); as_buf_.assign(np * as_stride_ + 64, 0);
        xs_base_ = align64(xs_buf_.data()); as_base_ = align64(as_buf_.data());
        for (size_t p = 0; p < np; ++p)
            if (fd_[(size_t) pick_g_[p]]->prep != nullptr) asptr_[p] = as_base_ + p * as_stride_;
        /* the prep of h goes in bands of the gate/up round when every format can and every job holds whole blocks */
        band_ = true;
        for (int g = 0; g < job.n_groups; ++g) {
            const one_cpu_fmt* d = fd_[(size_t) g];
            if (d->prep == nullptr) continue;
            const int bv = d->blk_vals;
            if (d->prep_blocks == nullptr || bv <= 0 || upp_ % bv != 0 || g0.rb_gu % bv != 0 || (tail > 0 && tail < g0.rb_gu && tail % bv != 0)) band_ = false;
        }
        const double tp0 = prof.on ? Prof::now_ms() : 0.0;
        prep_x_all();
        if (prof.on) { prof.c_prep = Prof::now_ms() - tp0; prof.c_entries = job.n_groups; prof.c_picks = picks; }
        early_now_ = early_ && threads_ > 1;
        if (early_now_) {   /* one round: the gu jobs, then the down jobs; a down job waits for the end of the gu jobs of its expert (the jobs are claimed in order: a waited-for job is running) */
            const int ngu = (int) plan_.gu.size();
            left_.reset(new std::atomic<int>[(size_t) job.n_groups]);
            ready_.reset(new std::atomic<int>[(size_t) job.n_groups]);
            for (int g = 0; g < job.n_groups; ++g) { left_[(size_t) g].store(0); ready_[(size_t) g].store(0); }
            for (const auto& jb : plan_.gu) left_[(size_t) (jb.e / nh_)].fetch_add(1);
            fn_ = [this, ngu](int j) {
                if (j < ngu) {
                    run_gu(j);
                    const int g = plan_.gu[(size_t) j].e / nh_;
                    if (left_[(size_t) g].fetch_sub(1, std::memory_order_acq_rel) == 1) {   /* the last gu job of the expert: h whole, then the signal */
                        if (!band_) prep_h_group(g);
                        ready_[(size_t) g].store(1, std::memory_order_release);
                    }
                    return;
                }
                const int g = plan_.dn[(size_t) (j - ngu)].e / nh_;
                while (ready_[(size_t) g].load(std::memory_order_acquire) == 0) std::this_thread::yield();
                run_dn(j - ngu);
            };
            pool_.start(ngu + (int) plan_.dn.size(), fn_);
            if (prof.on) prof.c_gu0 = Prof::now_ms();
            return pending_ = ++next_;
        }
        fn_ = [this](int j) { run_gu(j); };
        pool_.start((int) plan_.gu.size(), fn_);   /* phase 0 runs on the workers now; the caller returns */
        if (prof.on) prof.c_gu0 = Prof::now_ms();
        return pending_ = ++next_;
    }
    void wait(one_lane_ticket t) {
        if (t <= 0 || t != pending_) return;
        const bool pf = prof.on;
        const double w0 = pf ? Prof::now_ms() : 0.0;
        double t_gu = 0.0, t_hq = 0.0, t_dn = 0.0;
        if (early_now_) {
            pool_.help();
            pool_.wait();
            pending_ = 0;
            if (pf) { const double now = Prof::now_ms(); t_gu = now - prof.c_gu0; prof_close(t_gu, t_hq, t_dn, w0, now); }
            return;
        }
        pool_.help();
        pool_.wait();
        const double w1 = pf ? Prof::now_ms() : 0.0;
        if (!band_) prep_h_all();
        const double w2 = pf ? Prof::now_ms() : 0.0;
        fn_ = [this](int j) { run_dn(j); };
        pool_.start((int) plan_.dn.size(), fn_);
        pool_.help();
        pool_.wait();
        pending_ = 0;
        if (pf) { const double w3 = Prof::now_ms(); t_gu = w1 - prof.c_gu0; t_hq = w2 - w1; t_dn = w3 - w2; prof_close(t_gu, t_hq, t_dn, w0, w3); }
    }
    /* HOT SWAP (unit HS-1): wait for the job in the pool, if there is one. A swap calls it before the family closes the model: a job in the pool reads the pack. No job: nothing. */
    void drain() { wait(pending_); }
    int jobs_gu() const { return (int) plan_.gu.size(); }
    int jobs_dn() const { return (int) plan_.dn.size(); }
    const Plan& plan() const { return plan_; }
    int rounds_prep() const { return rounds_prep_; }   /* the number of prep rounds run on the pool (a test reads it) */
    int slots_x() const { return (int) slot_x_.size(); }   /* the prepared x inputs of the last job (one for each x row and format) */

private:
    /* U10a2: the end of a call: sum the call, and print the line at each 1000th call */
    void prof_close(double t_gu, double t_hq, double t_dn, double w0, double now) {
        prof.prep += prof.c_prep; prof.gu += t_gu; prof.hq += t_hq; prof.dn += t_dn; prof.wait += now - w0;
        prof.entries += prof.c_entries; prof.picks += prof.c_picks; ++prof.calls;
        if (prof.calls % 1000 == 0) prof.line(stderr, prof_eng());
    }
    static unsigned char* align64(unsigned char* p) { return (unsigned char*) (((uintptr_t) p + 63) & ~(uintptr_t) 63); }
    /* a round on the pool (each item written by one job: the same bytes as the serial loop) or on the caller */
    void prep_round(int items, int round_min, const std::function<void(int)>& one) {
        const bool round = items >= 2 && (overlap_ == 1 || (overlap_ < 0 && round_min > 0 && items >= round_min)) && threads_ > 1;
        if (!round) { for (int i = 0; i < items; ++i) one(i); return; }
        ++rounds_prep_;
        fnp_ = one;
        pool_.start(items, fnp_);
        pool_.help();
        pool_.wait();
    }
    void prep_x_all() {
        const int ns = (int) slot_x_.size();
        if (ns == 0) return;
        const int hid = hid_;
        /* the format of a slot: the first group that uses it */
        slot_f_.assign((size_t) ns, nullptr);
        for (size_t p = 0; p < xslot_.size(); ++p)
            if (xslot_[p] >= 0 && slot_f_[(size_t) xslot_[p]] == nullptr) slot_f_[(size_t) xslot_[p]] = fg_[(size_t) pick_g_[p]];
        prep_round(ns, slot_f_[0]->prep_round_min, [this, hid](int s) { slot_f_[(size_t) s]->prep(slot_f_[(size_t) s], slot_x_[(size_t) s], hid, xs_base_ + (size_t) s * xs_stride_); });
    }
    void prep_h_all() {
        const int np = (int) pick_g_.size();
        int items = 0, rmin = 0;
        for (int p = 0; p < np; ++p)
            if (asptr_[(size_t) p] != nullptr) { ++items; rmin = fd_[(size_t) pick_g_[(size_t) p]]->prep_round_min; }
        if (items == 0) return;
        prep_round(np, rmin, [this](int p) {
            if (asptr_[(size_t) p] == nullptr) return;
            const one_cpu_fmt* d = fd_[(size_t) pick_g_[(size_t) p]];
            d->prep(d, aptr_[(size_t) p], units_, asptr_[(size_t) p]);
        });
    }
    void prep_h_group(int g) {   /* the prep of h of the picks of ONE group (the early form) */
        const one_cpu_fmt* d = fd_[(size_t) g];
        if (d->prep == nullptr) return;
        const int p0 = pick0_[(size_t) g];
        for (int i = 0; i < job_.groups[g].n; ++i) d->prep(d, aptr_[(size_t) (p0 + i)], units_, asptr_[(size_t) (p0 + i)]);
    }
    void run_gu(int j) {
        const auto& jb = plan_.gu[(size_t) j];
        const int g = jb.e / nh_, X = jb.e % nh_;
        const one_lane_group& G = job_.groups[g];
        const one_cpu_fmt* f = fg_[(size_t) g];
        const int p0 = pick0_[(size_t) g], u0 = jb.r0, u1 = jb.r1, nu = u1 - u0;
        const int cap = f->max_n > 0 ? std::min(f->max_n, kMaxN) : 8;
        static thread_local std::vector<float> tmp;
        for (int c0 = 0; c0 < G.n; c0 += cap) {
            const int cn = std::min(cap, G.n - c0);
            const float* xp[kMaxN]; const void* xs[kMaxN]; float* ap[kMaxN];
            for (int i = 0; i < cn; ++i) {
                const size_t p = (size_t) (p0 + c0 + i);
                xp[i] = xptr_[p];
                xs[i] = xslot_[p] >= 0 ? (const void*) (xs_base_ + (size_t) xslot_[p] * xs_stride_) : nullptr;
                ap[i] = aptr_[p] + (size_t) X * (size_t) upp_ + u0;   /* the place of the activation of unit u0 of this part */
            }
            if (f->gu_fused != nullptr) {
                f->gu_fused(f, &G.gate[X], &G.up[X], u0, u1, xs, cn, ap, G.lim);
            } else {
                tmp.resize((size_t) 2 * cn * nu);
                float* gp[kMaxN]; float* upp[kMaxN];
                for (int i = 0; i < cn; ++i) { gp[i] = tmp.data() + (size_t) i * nu; upp[i] = tmp.data() + (size_t) (cn + i) * nu; }
                f->rows(f, &G.gate[X], u0, u1, xp, xs, cn, gp);
                f->rows(f, &G.up[X], u0, u1, xp, xs, cn, upp);
                for (int i = 0; i < cn; ++i)
                    for (int r = 0; r < nu; ++r) {
                        const float gv = gp[i][r], uv = upp[i][r];
                        float a = G.act_kind == 1 ? cpu::situ(gv, uv, G.cap_g, G.cap_u) : cpu::swiglu_clamp(gv, uv, G.lim);
                        if (G.post_f16 != nullptr) {
                            uint16_t bits;
                            std::memcpy(&bits, G.post_f16 + (size_t) (X * upp_ + u0 + r) * 2, 2);
                            a = a * (1.0f / cpu::f16_to_f32(bits));
                        }
                        ap[i][r] = a;
                    }
            }
        }
        if (band_) {   /* the bands of h: the prepared input of the down matrix, block by block, in the same job */
            const one_cpu_fmt* d = fd_[(size_t) g];
            if (d->prep != nullptr) {
                const int bv = d->blk_vals, a0 = X * upp_ + u0, a1 = X * upp_ + u1;
                for (int i = 0; i < G.n; ++i) {
                    const size_t p = (size_t) (p0 + i);
                    d->prep_blocks(d, aptr_[p] + a0, a0 / bv, a1 / bv, asptr_[p], units_);
                }
            }
        }
    }
    void run_dn(int j) {
        const auto& jb = plan_.dn[(size_t) j];
        const int g = jb.e / nh_, X = jb.e % nh_;
        const one_lane_group& G = job_.groups[g];
        const one_cpu_fmt* d = fd_[(size_t) g];
        const int p0 = pick0_[(size_t) g], r0 = jb.r0, r1 = jb.r1;
        const int cap = d->max_n > 0 ? std::min(d->max_n, kMaxN) : 8;
        for (int c0 = 0; c0 < G.n; c0 += cap) {
            const int cn = std::min(cap, G.n - c0);
            const float* xp[kMaxN]; const void* xs[kMaxN]; float* yp[kMaxN];
            for (int i = 0; i < cn; ++i) {
                const size_t p = (size_t) (p0 + c0 + i);
                xp[i] = aptr_[p];
                xs[i] = asptr_[p];
                yp[i] = yptr_[p] + (size_t) X * (size_t) hpp_ + r0;
            }
            d->rows(d, &G.down[X], r0, r1, xp, xs, cn, yp);
        }
    }
    pool::Pool pool_;
    int threads_;
    int overlap_ = -1, rounds_prep_ = 0;
    bool early_ = false, early_now_ = false;
    std::unique_ptr<std::atomic<int>[]> left_, ready_;
    int units_ = 0, hid_ = 0, nh_ = 1, upp_ = 0, hpp_ = 0;
    bool band_ = false;
    one_lane_job job_{};
    Plan plan_;
    std::vector<const one_cpu_fmt*> fg_, fd_, slot_f_;
    std::vector<int> pick_g_, pick0_, xslot_, slot_fmt_;
    std::vector<const float*> xptr_, slot_x_;
    std::vector<float*> aptr_, yptr_;
    std::vector<unsigned char*> asptr_;
    std::vector<float> act_;
    std::vector<unsigned char> xs_buf_, as_buf_;
    unsigned char* xs_base_ = nullptr;
    unsigned char* as_base_ = nullptr;
    size_t xs_stride_ = 0, as_stride_ = 0;
    std::function<void(int)> fn_, fnp_;
    one_lane_ticket pending_ = 0, next_ = 0;
};

/* one/ink7b1: the CPU list of a lane that the caller gives no list for (the F1 item of the DeepSeek lane fix, exec/ident-ds-bisect/fallback/patch_one_LANEFIX.py). A new Linux thread takes the affinity of its creator:
 * when the first call of the lane runs on a pinned thread (the probe thread, the service thread), every worker runs on ONE CPU. The list is the CPUs that the process may use: the larger of the list of the calling
 * thread and the list of the process (the thread of the process id). Worker i is pinned to list[i % n]. Not Linux (or the call fails): an empty list = the parent form (no pin). */
inline std::vector<int> affinity_list() {
    std::vector<int> v;
#ifndef _WIN32
    cpu_set_t a, b;
    CPU_ZERO(&a);
    CPU_ZERO(&b);
    const int ca = sched_getaffinity(0, sizeof(a), &a) == 0 ? CPU_COUNT(&a) : 0;
    const int cb = sched_getaffinity(getpid(), sizeof(b), &b) == 0 ? CPU_COUNT(&b) : 0;
    const cpu_set_t& m = ca >= cb ? a : b;
    for (int c = 0; c < CPU_SETSIZE; ++c)
        if (CPU_ISSET(c, &m)) v.push_back(c);
#endif
    return v;
}
/* The CPU of each of n workers (the host test of the pin list): worker i on allowed[i % size]. Empty when there is no list or no worker. */
inline std::vector<int> pin_cpus(const std::vector<int>& allowed, int workers) {
    std::vector<int> out;
    if (allowed.empty() || workers < 1) return out;
    for (int i = 0; i < workers; ++i) out.push_back(allowed[(size_t) i % allowed.size()]);
    return out;
}
/* ---------------------------------------------------------------- B4p (UB-T4, quota cap only; FABLE-RULING-K16Q-5DEC.md section 12 item 2)
 * The thread cap of the lane pool under a container CPU quota (a spinning pool larger than the quota is throttled). The quota rule is the one of upstream 87a7e7ec7 ink_cgroup_cpu_quota
 * (pool of quota - 1, at least 2). The lane probe (the timed rounds of both lanes, the verdict rule, the engine caller) is NOT in the product: its verdict must stand before the
 * workers spawn, and the core has no form for that yet. Backlog row: "lane probe: verdict before the workers spawn; core form first".
 * STRATA_ONE_LANE_PROBE: unset, "", 0, off = no quota cap (the parent). 1, on, best, old = the quota cap. Another value = fault, exit 2.
 * Alias: STRATA_INK_LANE_PROBE_OLD (map best>>0,on>>0,1>>0,off>-,0>-,old>1: the old name 1 = old = the quota cap on, same effect as best; the old name 0 or unset = no change; see one-alias.b4.rows.txt). */
namespace probe {
enum { MODE_OFF = 0, MODE_BEST = 1, MODE_OLD = 2, MODE_BAD = -1 };
inline int mode_parse(const char* v) {
    if (v == nullptr || *v == '\0' || std::strcmp(v, "0") == 0 || std::strcmp(v, "off") == 0) return MODE_OFF;
    if (std::strcmp(v, "1") == 0 || std::strcmp(v, "on") == 0 || std::strcmp(v, "best") == 0) return MODE_BEST;
    if (std::strcmp(v, "old") == 0) return MODE_OLD;
    return MODE_BAD;
}
/* The mode of the process (the ONE parser is mode_parse; the readers are mode() and probe_check()). A bad value: one line, exit 2. Read once. */
inline std::atomic<int>& mode_state() { static std::atomic<int> s{-2}; return s; }   /* -2 not read */
inline int mode() {
    int v = mode_state().load(std::memory_order_relaxed);
    if (v == -2) {
        const char* s = env("STRATA_ONE_LANE_PROBE");
        v = mode_parse(s);
        if (v == MODE_BAD) {
            std::fprintf(stderr, "[one-fault] STRATA_ONE_LANE_PROBE: \"%s\" is not off, best or old: stop (exit 2)\n", s);
            std::fflush(stderr);
            std::_Exit(2);
        }
        mode_state().store(v, std::memory_order_relaxed);
    }
    return v;
}
/* The thread cap under a container quota: a spinning pool larger than the quota is throttled. quota_cpus 0 = no quota = no change. */
inline int quota_cap(int threads, double quota_cpus) {
    if (!(quota_cpus > 0.0)) return threads;
    const int q = std::max(2, (int) quota_cpus - 1);
    return threads > q ? q : threads;
}
/* The container quota in CPUs (0 = none). Linux, with the header of the tree (include/strata/kernels/cpu/cgroup_cpu.hpp): /sys/fs/cgroup and /proc/self/cgroup. */
inline double container_quota() {
#if !defined(_WIN32) && defined(__has_include)
#if __has_include("strata/kernels/cpu/cgroup_cpu.hpp")
    std::string self;
    if (FILE* f = std::fopen("/proc/self/cgroup", "r")) {
        char b[512];
        size_t n;
        while ((n = std::fread(b, 1, sizeof b, f)) > 0) self.append(b, n);
        std::fclose(f);
    }
    return ::strata::kernels::cpu::cgroup_cpu_quota_at("/sys/fs/cgroup", self);
#endif
#endif
    return 0.0;
}
}  // namespace probe

/* The one place that makes the lane (both engines): threads = the thread rule (env or option, else the engine's own count); workers = threads - 1.
 * spin_us 20000 = the DeepSeek value (a worker spins through the layers of one token: ds4_model.cu:7821). Returns the lane (an existing lane is kept). */
inline std::unique_ptr<Lane>& the_lane();
inline Lane* ensure_lane(int engine_threads, int cli_threads = 0, const std::vector<int>& cpus = {}) {
    auto& l = the_lane();
    if (!l) {
        const int want = resolve_threads(cli_threads);
        int th = std::max(1, want > 0 ? want : engine_threads);
        if (want <= 0 && probe::mode() != probe::MODE_OFF) {   /* B4: the pool stays under the container quota (no thread count from the user); switch off = no change */
            const int capped = probe::quota_cap(th, probe::container_quota());
            if (capped != th) std::fprintf(stderr, "[one-lane] pool %d -> %d threads: the container CPU quota is lower (a larger spinning pool is throttled)\n", th, capped);
            th = capped;
        }
        std::vector<int> pins = cpus;   /* one/ink7b1: no list from the caller = the allowed CPUs, worker i on list[i % n]; a list from the caller is not changed */
        if (pins.empty() && th > 1 && on()) {  /* U9d: no pin with the lane unset */
            pins = pin_cpus(affinity_list(), th - 1);
            if (!pins.empty()) {   /* the lane is made one time: the list is logged one time */
                char lb[160];
                size_t o = 0;
                for (size_t i = 0; i < pins.size() && i < 16 && o + 8 < sizeof(lb); ++i) o += (size_t) std::snprintf(lb + o, sizeof(lb) - o, "%s%d", i ? "," : "", pins[i]);
                lb[o < sizeof(lb) ? o : sizeof(lb) - 1] = '\0';
                std::fprintf(stderr, "[one-lane] PIN workers %d cpus %s%s\n", th - 1, lb, pins.size() > 16 ? ",..." : "");
            }
        }
        l.reset(new Lane(th - 1, pins, 20000));
    }
    return l.get();
}

inline std::unique_ptr<Lane>& the_lane() { static std::unique_ptr<Lane> l; return l; }

/* E2 unit FMT (lifted from the lane module of a family: init_pool). The entry point of a family that has a PC profile: the lane with its workers pinned to the P-cores of the PC.
 * cpus = the P-core list: ::strata::one::one_cpu_list(pcore_text(pc)) (core/one_io.hpp, one_lane_env.hpp); an empty list = no list from here (ensure_lane takes the allowed CPUs).
 * The thread count when no switch gives one = default_threads(pc, cpus.size()). STRATA_ONE_LANE_THREADS wins (resolve_threads in ensure_lane). It makes no second lane: ensure_lane keeps an existing one.
 * One line to log: [one-lane] POOL {"threads":N,"pcores":N,"pinned":0|1}. */
inline Lane* init_pool(const strata_oc_facts* pc, const std::vector<int>& cpus, FILE* log = stderr) {
    if (log == nullptr) log = stderr;
    Lane* lane = ensure_lane(default_threads(pc, cpus.size()), 0, cpus);
    std::fprintf(log, "[one-lane] POOL {\"threads\":%d,\"pcores\":%d,\"pinned\":%d}\n", lane->threads(), (int) cpus.size(), cpus.empty() ? 0 : 1);
    return lane;
}

/* ---------------------------------------------------------------- the auto rule
 * The route is NOT here (Fable ROUTE RULE, FABLE-ENGINE-MODEL.md section 7): ONE route function lives in core/one_place.hpp (one_route, one_route_decide, one_route_time_ms).
 * The lane is the executor: it runs the CPU experts that the route picks (one_lane_submit). The auto rule below asks one_route_time_ms for the time of the reference expert
 * on each route; it has no cost formula of its own. The time of one expert is linear in its picks, so the time for p picks (p may be a fraction, the profile value
 * STRATA_ONE_LANE_REF_PICKS) is t(1) + (p - 1) x (t(2) - t(1)), with t(1) and t(2) from one_route_time_ms.
 * 1 = the lane is on, 0 = off, -1 = NO VERDICT (a rate has no record: one_pairs_ok refuses it; the lane stays off and one STATE line says why).
 * The reference expert is the write step expert of the pair: p picks and its bytes (both from the PC profile or the pair data; NO default value in code). */
inline int auto_on(const OnePairRates& r, double p, long long bytes) {
    if (!one_pairs_ok(&r) || p < 1.0 || bytes <= 0) return -1;
    auto ms = [&](int kind) {
        OneColdPick c1{0, 1, 1, bytes}, c2{0, 2, 1, bytes};
        const double a = one_route_time_ms(&c1, 1, &r, &kind), b = one_route_time_ms(&c2, 1, &r, &kind);
        return a + (p - 1.0) * (b - a);
    };
    const double cpu = ms(ONE_CPU), lnk = ms(ONE_LINK), stg = ms(ONE_STAGE);
    return cpu < std::min(lnk, stg) ? 1 : 0;
}
/* The choice of the tuning of the CPU lane (unit U-DS-LANE-CFG, row DS-012; the rule of tune_lane of the DeepSeek family, ds4_model.cu at 390304d6:8160-8163):
 * best[i] = the best round of set i (ms); the set with the least time wins, ties go to the first one that is least when the scan starts at the base; the
 * least set replaces the base only when it is faster by more than `gain`. The first form of this function took the first set that beat the base and then
 * needed `gain` again for the next: for 3 sets or more it chose another set than the family did (finding F1 of the unit report). Returns the index. */
inline int pick_threads(const double* best, int n, int base, double gain) {   /* U-ADAPT-CORE: no default gain */
    int pick = base;
    for (int i = 0; i < n; ++i)
        if (best[i] < best[pick]) pick = i;
    if (pick != base && best[pick] > best[base] * (1.0 - gain)) pick = base;
    return pick;
}

/* ---------------------------------------------------------------- the lane set (unit U-DS-LANE-CFG, rows DS-009 to DS-012)
 * The ways a host's CPUs can serve the CPU lane, the rule that the lane's experts fit the RAM, and the measure loop that picks one way. The device and the
 * model parts are ports of the family (a topology row type, a probe call, a pool swap); the numbers are data rows (pair.lane.tune.*, CARRIED from the family
 * constants: no constant in the core). */
struct Cfg {
    std::string name;
    std::vector<std::vector<int>> cpus;   // one CPU list for each part X (NH parts), in the order of the workers
    bool measured = true;                 // false: by hand only (the tuning does not time it)
};
/* topo: each part's physical cores (Core has `cpus`, the logical CPUs of the core, first one first, and `eff`, its efficiency class). The ways, in order:
 *   cores   a thread a physical core
 *   smt     a thread a logical CPU: every core's first CPU, then the siblings (only a CPU with SMT; by hand only: measured = false)
 *   pcores  the cores of the top efficiency class alone (only when the classes differ: a hybrid CPU)
 *   node    node 0's cores alone (in place on two parts or more, one pool: a pool that spins on two sockets syncs across them) */
template <class Core>
inline std::vector<Cfg> cfg_sets(const std::vector<std::vector<Core>>& topo, int nh, bool file_experts) {
    std::vector<std::vector<Core>> parts = topo;
    if ((int) parts.size() < nh && !parts.empty()) {   // (one node, nh parts: its cores split in nh)
        std::vector<Core> all = parts[0];
        parts.assign((size_t) nh, {});
        for (size_t i = 0; i < all.size(); ++i) parts[i * (size_t) nh / all.size()].push_back(all[i]);
    }
    const bool one_over_all = file_experts && nh == 1 && parts.size() > 1;
    if (one_over_all)
        for (size_t Y = 1; Y < parts.size(); ++Y) parts[0].insert(parts[0].end(), parts[Y].begin(), parts[Y].end());
    parts.resize((size_t) std::max(1, std::min((int) parts.size(), std::max(nh, 1))));
    auto make = [&](const std::string& name, bool smt, const std::function<bool(const Core&)>& keep) {
        Cfg c;
        c.name = name;
        for (const auto& p : parts) {
            std::vector<int> v;
            for (size_t k = 0; k < (smt ? 4u : 1u); ++k)
                for (const Core& co : p)
                    if (keep(co) && k < co.cpus.size()) v.push_back(co.cpus[k]);
            c.cpus.push_back(v);
        }
        return c;
    };
    std::vector<Cfg> out = {make("cores", false, [](const Core&) { return true; })};
    bool smt = false, mixed = false;
    int top = 0;
    for (const auto& p : parts)
        for (const Core& co : p) {
            smt = smt || co.cpus.size() > 1;
            top = std::max(top, co.eff);
        }
    for (const auto& p : parts)
        for (const Core& co : p) mixed = mixed || co.eff != top;
    if (smt) {
        out.push_back(make("smt", true, [](const Core&) { return true; }));
        out.back().measured = false;
    }
    if (mixed) out.push_back(make("pcores", false, [top](const Core& co) { return co.eff == top; }));
    if (one_over_all && !topo.empty()) {
        Cfg c;
        c.name = "node";
        c.cpus.emplace_back();
        for (const Core& co : topo[0]) c.cpus[0].push_back(co.cpus[0]);
        out.push_back(c);
    }
    return out;
}

/* Do the experts of the CPU lane fit the RAM, so that all of them are copied in at load (no demand store)? All or none. lane_bytes: the experts that the GPUs will
 * not hold; ram_avail: the RAM that this process can still get (~0: unknown, so no); ram_margin: what is left to the rest; commit_room: what a system with a
 * commit charge still lets the process commit (1e300: no such limit). */
inline bool copy_fits(double lane_bytes, uint64_t ram_avail, double ram_margin, double commit_room) {
    if (!(lane_bytes > 0.0) || ram_avail == ~uint64_t{0}) return false;
    return lane_bytes + ram_margin <= (double) ram_avail && lane_bytes <= commit_room;
}
/* The rule, in the order of the parent function cpu_lane_fits_ram. The port P is the family's state; each method is called when the rule needs it and not
 * before (the order of the calls is the order of the parent):
 *   explicit_choice()  a size or a way that the user gave stands (a CPU lane that the family does not decide)
 *   copy_all()         the text of the copy-all switch (nullptr: not set); a switch that is set decides: on only when the RAM is known
 *   charged()          a device whose memory the system charges to the commit (an integrated GPU): its experts are already in this RAM, so no copy
 *   avail()            the RAM that the process can get (~0: unknown)
 *   lane_bytes()       the experts that the GPUs will not hold, in bytes; a negative value: the model has no routed experts to place
 *   margin(), commit_room() */
template <class P>
inline bool fits_ram(const P& p) {
    if (p.explicit_choice()) return false;
    if (const char* v = p.copy_all()) return std::atoi(v) != 0 && p.avail() != ~uint64_t{0};
    if (p.charged()) return false;
    const uint64_t avail = p.avail();
    if (avail == ~uint64_t{0}) return false;
    const double lane = p.lane_bytes();
    if (lane < 0.0) return false;
    const double margin = p.margin();   // (the order of the 2 questions is fixed here: the order of evaluation of arguments is not)
    const double room = p.commit_room();
    return copy_fits(lane, avail, margin, room);
}

/* The rows of the tuning (pair.lane.tune.*, the pair file of the run; CARRIED: the values of the family constants of 390304d6). Each row is needed: a row that is
 * missing or out of range turns the tuning off and `why` names the row (the lane keeps the first way: cores). per: experts of one probe call; sets: sets of
 * experts that the probe goes round; rounds, calls: rounds and timed calls; gain: the least gain of a set over the base; warm_ms, busy_ms: the busy time before
 * the rounds and before each timing; rest_ms: the rest before each timing (the workers of the last set sleep). */
struct TuneRows {
    int per = 0, sets = 0, rounds = 0, calls = 0, warm_ms = 0, busy_ms = 0, rest_ms = 0;
    double gain = -1.0;
    const char* why = "no pair facts";
    bool ok() const { return why == nullptr; }
};
inline TuneRows tune_rows(const strata_one_facts* f) {
    TuneRows r;
    if (f == nullptr) return r;
    auto num = [&](const char* key, int* out, double lo, double hi) {
        double v = 0.0;
        if (!strata_one_fact_dbl(f, key, &v) || v != std::floor(v) || v < lo || v > hi) { r.why = key; return false; }
        *out = (int) v;
        return true;
    };
    r.why = nullptr;
    if (!(num("pair.lane.tune.per", &r.per, 1, 1e6) && num("pair.lane.tune.sets", &r.sets, 2, 1e6) && num("pair.lane.tune.rounds", &r.rounds, 1, 1e6) &&
          num("pair.lane.tune.calls", &r.calls, 2, 1e6) && num("pair.lane.tune.warm_ms", &r.warm_ms, 0, 1e6) && num("pair.lane.tune.busy_ms", &r.busy_ms, 0, 1e6) &&
          num("pair.lane.tune.rest_ms", &r.rest_ms, 0, 1e6)))
        return r;
    if (r.calls % 2 != 0) { r.why = "pair.lane.tune.calls (even: the time of a round is the median of the 2 middle calls)"; return r; }
    double g = 0.0;
    if (!strata_one_fact_dbl(f, "pair.lane.tune.gain", &g) || !(g >= 0.0 && g < 1.0)) { r.why = "pair.lane.tune.gain"; return r; }
    r.gain = g;
    return r;
}
/* The measure loop of the tuning: n sets (the base is `cur`), each timed in rounds taken in turns (other work on the host hits them alike), each round's
 * median kept, the best round of a set returned (interference only adds time). The family gives the calls: call() = one probe call on the pools that are in use;
 * swap(i) = put set i in use (or, the second time, the base back); now() = the clock in ms; rest(ms) = sleep. The probe goes round `sets` sets of experts, so
 * the first pass over them reads their pages in. The choice is pick_threads. */
template <class Call, class Swap, class Now, class Rest>
inline std::vector<double> tune_measure(size_t n, size_t cur, const TuneRows& r, size_t sets, Call call, Swap swap, Now now, Rest rest) {
    std::vector<double> best(n, 1e30);
    auto busy = [&](double ms) {
        for (const double t0 = now(); now() - t0 < ms;) call();
    };
    for (size_t s = 0; s < sets; ++s) call();
    busy((double) r.warm_ms);
    std::vector<double> t((size_t) r.calls);
    for (int rd = 0; rd < r.rounds; ++rd)
        for (size_t j = 0; j < n; ++j) {
            const size_t i = (j + (size_t) rd) % n;
            rest(r.rest_ms);
            if (i != cur) swap(i);
            busy((double) r.busy_ms);
            for (int c = 0; c < r.calls; ++c) {
                const double a = now();
                call();
                t[(size_t) c] = now() - a;
            }
            if (i != cur) swap(i);
            std::sort(t.begin(), t.end());
            best[i] = std::min(best[i], 0.5 * (t[(size_t) r.calls / 2 - 1] + t[(size_t) r.calls / 2]));
        }
    return best;
}
/* THE TUNING OF THE CPU LANE (unit U-DS-LANE-CFG, row DS-012): the flow of the family's tune_lane, once for every family. The port P is what the family has
 * of its own - its pools, its probe call on one layer's experts, its report. In the order of the parent:
 *   fixed()            the way was asked for (--cpu-threads, a name in STRATA_DS4_CPU_LANE) or there are no pools: no tuning
 *   cfgs()             the ways of this host (cfg_sets); the ways that are not measured (by hand only) go out; fewer than 2: nothing to measure
 *   rows()             the data rows pair.lane.tune.*; a row that is missing: off(why) and no tuning
 *   probe(per, sets)   the family finds the layer with the most lane experts and builds the sets of the probe; false: too few experts (fewer than 2 x per)
 *   cur_name()         the way in use; prepare(cfgs, cur): the family builds the pools of the other ways
 *   on_probe(fn)       runs fn on the probe thread (pinned to the service CPU); n_sets(), call(), swap(i), now(), rest(ms): see tune_measure
 *   finish(...)        the report, the pools and the names of the chosen way, the line on stderr */
template <class P>
inline void tune_run(P& p) {
    if (p.fixed()) return;
    std::vector<Cfg> cfgs = p.cfgs();
    cfgs.erase(std::remove_if(cfgs.begin(), cfgs.end(), [](const Cfg& c) { return !c.measured; }), cfgs.end());
    if (cfgs.size() < 2) return;
    const TuneRows tr = p.rows();
    if (!tr.ok()) {
        p.off(tr.why);
        return;
    }
    if (!p.probe(tr.per, tr.sets)) return;
    size_t cur = 0;
    for (size_t i = 0; i < cfgs.size(); ++i)
        if (cfgs[i].name == p.cur_name()) cur = i;
    p.prepare(cfgs, cur);
    std::vector<double> best;
    p.on_probe([&] {
        best = tune_measure(cfgs.size(), cur, tr, p.n_sets(), [&] { p.call(); }, [&](size_t i) { p.swap(i); }, [&] { return p.now(); }, [&](int ms) { p.rest(ms); });
    });
    const size_t pick = (size_t) pick_threads(best.data(), (int) cfgs.size(), (int) cur, tr.gain);
    p.finish(cfgs, cur, pick, best, tr.per);
}
/* One STATE line (rule of FAEP 3.9): the route, the thread set, the job counts, the format names, the auto verdict, the answer hash of the last call.
 * via=one: the job of this file ran it. jobs_gu and jobs_dn are the job counts of the last job (0 = no job ran yet). */
inline int state_line(FILE* log, const char* engine, int on, const char* why, int threads, int jobs_gu, int jobs_dn, const char* kern, unsigned long long hash) {
    if (log == nullptr) return 0;
    return std::fprintf(log, "[one-lane] STATE {\"engine\":\"%s\",\"on\":%d,\"via\":\"one\",\"why\":\"%s\",\"threads\":%d,\"jobs_gu\":%d,\"jobs_dn\":%d,\"kern\":\"%s\",\"hash\":\"%016llx\"}\n",
                        engine, on, why, threads, jobs_gu, jobs_dn, kern, hash);
}

/* The STATE line again at the end of the process (E4): it holds the job counts of the LAST job, so a leg that ran jobs shows jobs_gu > 0 and jobs_dn > 0. */
inline void state_at_exit(const char* engine, const char* kern) {
    static const char* eng = nullptr;
    static const char* kn = nullptr;
    eng = engine; kn = kern;
    prof_eng() = engine;
    static bool registered = false;
    if (registered) return;
    registered = true;
    (void) the_lane();   /* the lane static is built before the handler is registered: the handler runs before it is destroyed */
    std::atexit([] {
        auto& l = the_lane();
        state_line(stderr, eng, on() ? 1 : 0, "exit", l ? l->threads() : env_threads(), l ? l->jobs_gu() : 0, l ? l->jobs_dn() : 0, kn, 0ULL);   /* one/ink7lane: the lane thread count, not the env text */
        if (l) l->prof.line(stderr, eng);   /* U10a2: the last PROF line (the calls after the last 1000th); nothing when off or already printed */
    });
}

/* Submit a lane job and wait for it. Returns true only when the job ran (ticket > 0); false with a reason in *why on a refused or empty ticket (<= 0). */
inline bool run_sync(const one_lane_job* job, std::string* why = nullptr) {
    const one_lane_ticket t = ::one_lane_submit(job);
    if (t <= 0) {
        if (why != nullptr) {
            if (!the_lane()) *why = "the CPU lane pool is not started (one_lane_submit returned -1)";
            else if (job == nullptr || job->n_groups <= 0 || job->groups == nullptr) *why = "the CPU lane job is empty (one_lane_submit returned " + std::to_string((long long) t) + ")";
            else if (job->groups[0].rb_gu <= 0 || job->groups[0].rb_dn <= 0)
                *why = "the lane chunk rows pair.lane.rb_gu (" + std::to_string(job->groups[0].rb_gu) + ") and pair.lane.rb_dn (" + std::to_string(job->groups[0].rb_dn) + ") are not positive: run calibration leg C3 (tools/one/calib/kit/one_calib.sh)";
            else *why = "one_lane_submit refused the job (ticket " + std::to_string((long long) t) + ": check lane formats and group shapes)";
        }
        return false;
    }
    ::one_lane_wait(t);
    return true;
}

/* ---------------------------------------------------------------- the GPU-polled stream-split ring lane (CORE-LANE-STREAM, E5-R3-DS-018) */
template <int MaxTok>
struct RingEnt {
    int e = 0, n = 0, slot0 = 0;
    int tok[MaxTok] = {};
};

struct RingPick {
    int e = 0, ti = 0;
    float w = 0.0f;
};

template <class P>
inline void reduce_window(P& port, unsigned next, int T, const float* yd,
                          const float* wv, const int* tok_of, int nslots, int dim) {
    for (int t = 0; t < T && !port.faulted(); ++t) {
        bool any = false;
        for (int sl = 0; sl < nslots; ++sl) any = any || tok_of[sl] == t;
        if (!any) continue;
        float* o = port.resp_part(next, t);
        for (int e = 0; e < dim; ++e) o[e] = 0.0f;
        for (int sl = 0; sl < nslots; ++sl) {
            if (tok_of[sl] != t) continue;
            if (port.skip_slot(sl)) continue;
            const float* y = yd + (size_t) sl * (size_t) dim;
            for (int e = 0; e < dim; ++e) o[e] += wv[sl] * y[e];
        }
        port.set_cpu_flag(next, t, 1);
    }
}

inline void publish_resp(int* fault_ptr, int* cpu_ptr, int win_cap,
                         volatile unsigned* seq_ptr, unsigned next, bool faulted) {
    *fault_ptr = faulted ? 1 : 0;
    if (*fault_ptr != 0)
        for (int t = 0; t < win_cap; ++t) cpu_ptr[t] = 0;
    std::atomic_thread_fence(std::memory_order_release);
    *seq_ptr = next;
}

template <class P>
inline void serve_ring(P& port) {
    using Ent = RingEnt<P::kEntMax>;
    unsigned next = 1;
    int64_t lt_prev = 0;
    auto last = std::chrono::steady_clock::now();
    std::vector<Ent> ents;
    std::vector<RingPick> picks;
    std::vector<float> wv;
    std::vector<int> tok_of;
    while (!port.quit()) {
        const volatile unsigned* seqp = port.req_seq(next);
        if (*seqp != next) {
            if (port.idle_step()) {
                last = std::chrono::steady_clock::now();
                continue;
            }
            pool::ring_wait_step(seqp, next, last, port.spin_ms(), port.nap_us(), port.hires_nap());
            continue;
        }
        std::atomic_thread_fence(std::memory_order_acquire);
        ::strata::lanetrace::Call lrec;
        const bool lrec_on = ::strata::lanetrace::on();
        if (lrec_on) lrec.seen = ::strata::lanetrace::now();
        int lp_k = 0;
        int li = -1, T = 1;
        port.begin_req(next, &li, &lp_k, &T);
        if (li >= 0) {
            port.before_layer(next, li, T);
            ents.clear();
            picks.clear();
            wv.clear();
            tok_of.clear();
            const int lk = port.layer_k(li);
            const int k_stride = lk > 0 ? lk : 1;
            for (int t = 0; t < T; ++t) {
                for (int i = 0; i < lk; ++i) {
                    int e = -1;
                    float w = 0.0f;
                    if (port.take_pick(next, li, t, i, &e, &w)) {
                        picks.push_back({e, t * k_stride + i, w});
                    }
                }
            }
            std::sort(picks.begin(), picks.end(), [](const RingPick& a, const RingPick& b) {
                return a.e != b.e ? a.e < b.e : a.ti < b.ti;
            });
            const int cap = port.ent_cap(li);
            int nslots = 0;
            for (size_t a = 0; a < picks.size();) {
                Ent en;
                en.e = picks[a].e;
                en.slot0 = nslots;
                en.n = 0;
                while (a < picks.size() && picks[a].e == en.e && en.n < cap && en.n < P::kEntMax) {
                    const int t = picks[a].ti / k_stride;
                    en.tok[en.n++] = t;
                    tok_of.push_back(t);
                    wv.push_back(picks[a].w);
                    ++nslots;
                    ++a;
                }
                ents.push_back(en);
            }
            port.after_split(next, li, T, ents, wv.data(), tok_of.data(), nslots);
            if (!ents.empty() && !port.lane_skip()) {
                if (lrec_on) {
                    lrec.mode = 2;
                    lrec.layer = li;
                    lrec.M = T;
                    lrec.entries = (int) ents.size();
                    lrec.jobs = nslots;
                    lrec.bytes = port.layer_bytes(li) * (int64_t) ents.size();
                    lrec.plan = lrec.pub = ::strata::lanetrace::now();
                }
                const float* yd = port.compute(next, li, T, ents, wv.data(), nslots);
                if (lrec_on) lrec.own = lrec.join = ::strata::lanetrace::now();
                if (yd != nullptr) {
                    reduce_window(port, next, T, yd, wv.data(), tok_of.data(), nslots, port.dim());
                }
                port.after_compute(next, li, T, nslots, ents);
            }
        }
        port.before_publish(next, li);
        publish_resp(port.resp_fault_ptr(next), port.resp_cpu_ptr(next), port.win_cap(), port.resp_seq_ptr(next), next, port.faulted());
        if (lrec_on && lrec.plan != 0) {
            lrec.ack = ::strata::lanetrace::now();
            lrec.idle = lt_prev != 0 ? lrec.seen - lt_prev : -1;
            lrec.phase = lp_k;
            lrec.call = ::strata::lanetrace::new_call();
            ::strata::lanetrace::call(lrec);
            lt_prev = lrec.ack;
        }
        port.after_publish();
        ++next;
        last = std::chrono::steady_clock::now();
    }
}

}  // namespace strata::one::lane

extern "C" {
inline one_lane_ticket one_lane_submit(const struct one_lane_job* job) {
    auto& l = strata::one::lane::the_lane();
    return (l && job != nullptr) ? l->submit(*job) : -1;
}
inline void one_lane_wait(one_lane_ticket t) {
    auto& l = strata::one::lane::the_lane();
    if (l) l->wait(t);
}
}

#endif /* __cplusplus */
#endif /* STRATA_ONE_LANE_HPP */
