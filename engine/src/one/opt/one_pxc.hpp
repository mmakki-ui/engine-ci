// core/one_pxc.hpp - GAP-PXCW (lever PXC-W, FABLE-LEVER-GAPS L8): the card stage of the off-card (tier-1) expert bodies across write steps, and the
// host jobs of a visit. ASD-STE100.
// The RULES of the stage, one implementation: the same functions run on the host (tests/one/e4/SLOTS.sh) and in the kernels of core/one_pxc.cuh.
// Pure C++17 here; with nvcc the functions are __host__ __device__. No model constant: the table entry type E (fields body_off, tier) comes in as a template.
// Design: batch77/PXC-NOTES.md section 2 (class A: the table entry points at a card slot that holds the same bytes) and section 5 (LRU, a stamp a slot);
// desk/qwen4/plan/rulings/CORE-REDESIGN-14dec.md sections 4.7 and 10.4 (the host jobs, the open-visit rule, the drop at a publish).
//   plan_call   after the bin of one MoE call: each active expert of the tier t1 is a HIT (its slot is stamped) or a MISS (an LRU victim slot is taken;
//               the victim key gets its arena body_off back; a copy job is written). A slot stamped in this call or by an open visit is never a victim.
//               With an Ask (step a of the token driver): each active expert of the tier t_host is asked (a host job), and the visit opens.
//   copy_part   the copy jobs, in 4 KiB chunks over the parts (the blocks of the copy kernel), 16 B units when aligned, else bytes (copy_range).
//   commit      after the copy: the table entry of each job points at its slot.
//   pull_part   the host jobs: job i goes into the fixed host slot i after the ready flags of the host. No directory entry, no commit, no eviction.
//   host_serve  (E8) the host part of the host-job step: the answer of the host to the ask record (source, bytes, ready flags), written before seq. Callers: Stage::host_visit (the window path of Inkling2).
//   drop_layer  after a host upload of one layer table (E2 demote / promote): the slots of that layer are free (the upload wrote the arena offsets).
//   restore_all before a release, or before a mover publish (mask of its layers): every staged entry gets its arena offset back and its slot is free.
//   exact_plan / exact_give (U6, the exact lane of Inkling2, the single-visit form): the cold picks of one call get a slot and a card entry for ONE dispatch, then the entries go back; only with 1 open visit.
// Switch: STRATA_ONE_PXCW = <slots 1..1024> | auto (128 slots, the C of PXC-NOTES section 4). Unset or 0 = off: no code-1 slot. A bad value = one
// [one-pxcw] FAULT line and off. The host slots do not use the switch: their count is max_stage x the open visits (a data row; 0 = none).
#pragma once
#include <atomic>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>

#include "../core/one_place.hpp"

#if defined(__CUDACC__)
#define ONE_PXC_HD __host__ __device__
#else
#define ONE_PXC_HD
#endif

namespace one_pxc {

enum : int { C_HIT = 0, C_MISS = 1, C_SKIP = 2, C_EVICT = 3, C_BYTES = 4, C_CALLS = 5, C_N = 8 };
enum : int { kMaxJobs = 128 };   // structural: fixed IPC array size of Ask (mapped pinned host memory) and ExactSave
constexpr uint64_t kChunk = 4096;

inline int write_max_m() {
    const double w = one_row("pair.pxc.write_max_m");
    if (w >= 1.0) return static_cast<int>(w);
    const double r = one_row("pair.kv.read_m_max");
    return r >= 1.0 ? static_cast<int>(r) : 0;
}

inline int auto_slots(long long free_vram_b, long long expert_b) {
    const double row = one_row("pair.pxc.slots");
    if (row >= 1.0) return static_cast<int>(row);
    if (free_vram_b <= 0 || expert_b <= 0) return 0;
    const double share = one_row("pair.pxc.vram_share");
    const long long budget = share > 0.0 ? static_cast<long long>(static_cast<double>(free_vram_b) * share) : free_vram_b;
    long long s = budget / expert_b;
    if (s < 1) s = 1;
    const int cap = static_cast<int>(one_row("pair.pxc.max_slots"));
    if (cap >= 1 && s > cap) s = cap;
    return static_cast<int>(s);
}

inline int auto_slots_from_facts() {
    const double vram_mib = one_row("pc.gpu.vram_mib");
    double exp_b = one_row("m.expert_bytes");
    if (!(exp_b > 0.0)) exp_b = one_row("pair.lane.ref_bytes");
    if (!(vram_mib > 0.0) || !(exp_b > 0.0)) return 0;
    long long res_b = 0;
    const char* src = nullptr;
    (void)one_reserve_bytes(strata_one_params_facts(), 1, 0, 0, 0, 0, 0, 0, &res_b, &src, nullptr);
    long long free_b = (static_cast<long long>(vram_mib) << 20) - res_b;
    if (free_b < 0) free_b = 0;
    return auto_slots(free_b, static_cast<long long>(exp_b));
}

// The switch value: 0 = off, -1 = a bad value, else the slot count.
inline int parse_slots(const char* e) {
    if (e == nullptr) return 0;
    if (std::strcmp(e, "auto") == 0) {
        const double row = one_row("pair.pxc.slots");
        return row >= 1.0 ? static_cast<int>(row) : auto_slots_from_facts();
    }
    char* end = nullptr;
    const long v = std::strtol(e, &end, 10);
    if (end == e || *end != '\0') return -1;
    if (v == 0) return 0;
    if (v < 1 || v > INT_MAX) return -1;
    const int cap = static_cast<int>(one_row("pair.pxc.max_slots"));
    if (cap >= 1 && v > cap) return -1;
    return static_cast<int>(v);
}
inline int slots_env() {
    static const int s = [] {
        const char* e = strata_one_env("STRATA_ONE_PXCW");
        const int v = parse_slots(e);
        if (v < 0) std::fprintf(stderr, "[one-pxcw] {\"tp\":\"FAULT\",\"why\":\"STRATA_ONE_PXCW='%s' is not valid: the stage is off\"}\n", e);
        return v < 0 ? 0 : v;
    }();
    return s;
}
inline bool on() { return slots_env() > 0; }
// one/pxcw-e2p (row X4b): STRATA_ONE_PXCW_FORM = lru (the parent) | e2p (the E2P clock victim and max M = min(16, slots / 8)).
// Unset: the old name of the form (an alias row: 1 = e2p) reaches this name. A bad value = one FAULT line and lru. Read once.
enum : int { kFormLru = 0, kFormE2p = 1, kFormE2pPre = 2 };   // one/pxcw-e2ppre: kFormE2pPre
constexpr int C_HAND = 6;   // one/pxcw-e2p: the clock hand of the form e2p (cnt[6]; the parent does not use it)
inline int form_parse(const char* e) {
    if (e == nullptr || *e == '\0' || std::strcmp(e, "lru") == 0) return kFormLru;
    if (std::strcmp(e, "e2p") == 0) return kFormE2p;
    if (std::strcmp(e, "e2p-pre") == 0) return kFormE2pPre;   // one/pxcw-e2ppre
    return -1;
}
inline int form_env() {
    static const int f = [] {
        const char* e = strata_one_env("STRATA_ONE_PXCW_FORM");
        if (e == nullptr || *e == '\0') return static_cast<int>(kFormLru);   // unset: the parent (the old name of the form reaches the one name through its alias row)
        const int v = form_parse(e);
        if (v < 0) std::fprintf(stderr, "[one-pxcw] {\"tp\":\"FAULT\",\"why\":\"STRATA_ONE_PXCW_FORM='%s' is not lru, e2p or e2p-pre: lru\"}\n", e);
        return v < 0 ? static_cast<int>(kFormLru) : v;
    }();
    return f;
}
// one/pxcw-e2p: the largest M a call stages. lru: pair.pxc.write_max_m (fallback pair.kv.read_m_max). e2p: min(wm, nslots / pair.pxc.e2p_div).
inline int max_m(int form, int nslots) {
    const int wm = write_max_m();
    if (wm <= 0) return 0;
    if (form != kFormE2p && form != kFormE2pPre) return wm;   // one/pxcw-e2ppre: e2p-pre as e2p
    const int div = static_cast<int>(one_row("pair.pxc.e2p_div"));
    if (div < 1) return wm;
    const int m = nslots / div;
    return m < wm ? m : wm;
}

// The directory. All pointers are in one memory (the card for the kernels, the host for the test).
struct View {
    int32_t* slot_of = nullptr;        // [nkeys] the slot of the key, -1 = not staged
    uint64_t* arena_off = nullptr;     // [nkeys] the body_off of the key before the stage took it (the tier-1 arena offset)
    const uint32_t* body_b = nullptr;  // [nkeys] the body bytes of the key (host_meta body_bytes)
    int32_t* tag = nullptr;            // [nslots] the key in the slot, -1 = free
    uint32_t* stamp = nullptr;         // [nslots] the call clock of the last use, 0 = free
    uint32_t* clock = nullptr;         // [1]
    int32_t* njob = nullptr;           // [1]
    int32_t* job_key = nullptr;        // [max_jobs]
    int32_t* job_slot = nullptr;       // [max_jobs]
    unsigned long long* cnt = nullptr; // [C_N]
    int32_t* pre = nullptr;            // one/pxcw-e2ppre: [layers * (max_jobs + 1)] the tier-1 picks of the last call of each layer (count first); nullptr = no record
    uint32_t* open = nullptr;          // [2] the stamp of the oldest open visit (0 = none), the count of open visits
    int32_t max_jobs = 0;              // job buffer capacity (per call)
};

// ---- the host jobs (CORE-REDESIGN-14dec section 10.4): a body that is not on the card and is not code 1. The card asks (plan_call), the host writes a
// pinned source and ready flags, and the PULL copies job i into the fixed host slot i. No directory entry, no stamp, no eviction, no commit.
struct Mats { uint64_t off[3], bytes[3]; };   // the 3 matrices in a body (gate, up, down): family data
// One for each card, in mapped pinned host memory (the form of the DeepSeek pull record). "= the visit number" is the call clock of step a.
// One Ask serves all visits. The host reads n_ask and the lists BEFORE it writes seq; the PULL waits for seq; so the next visit writes the lists only after
// the host has read them. A visit that asks nothing writes n_ask = 0 and NOT asked: no PULL waits for it, so the host must not be woken for it.
struct Ask {
    uint32_t asked;                                  // card: = the visit number when n_ask and the lists are written; not written when n_ask == 0
    int32_t n_ask;                                   // card: the bodies asked; 0 = none; -1 = more than kMaxJobs (the step fails; asked is written)
    int32_t ask_key[kMaxJobs], ask_rows[kMaxJobs];   // card: layer * ne + expert; its rows in this call
    uint32_t seq;                                    // host: = the visit number when n_pull and src[] are written
    int32_t n_pull;                                  // host: the staged jobs of the visit, at most the host slots
    uint64_t src[kMaxJobs];                          // host: the card address of the pinned source of job i
    uint32_t ready[kMaxJobs][3];                     // host: = the visit number once matrix r of job i is read
    uint32_t bad[kMaxJobs];                          // host: = the visit number when a read of job i failed (written before ready)
    uint32_t done, failed;                           // card: = the visit number when the pull ended; when a job was not copied (the step fails)
    uint32_t nbytes[kMaxJobs];                       // host (E8): the bytes of job i, copied as one range at the start of its slot; 0 = the 3 matrices of Mats (the form of DeepSeek and Qwen4)
    int32_t win_act[kMaxJobs];                       // host (E8, a host-driven visit: the window path): the experts of the visit, in job order; the plan kernel reads them as `active`
    int32_t win_nact;                                // host (E8): the count of win_act
};
constexpr int kPullWords = 3 * kMaxJobs + 2;         // the card copy of the flags: [0] seq, [1 + 3i + r] matrix r of job i, [last] the parts done
struct PullShared { const uint8_t* src; uint32_t seq; int32_t n; uint32_t ok; };   // block shared memory of the PULL

// The bytes of the directory for nkeys keys, nslots slots, and max_jobs jobs per call (8-byte fields first).
inline size_t dir_bytes(int nkeys, int nslots, int max_jobs = 0) {
    const int mj = max_jobs > 0 ? max_jobs : nkeys;
    return static_cast<size_t>(nkeys) * (8 + 4 + 4) + static_cast<size_t>(nslots) * (4 + 4) + 8 + 2 * static_cast<size_t>(mj) * 4 +
           static_cast<size_t>(C_N) * 8 + 64;
}
// The directory view on a base address of dir_bytes(nkeys, nslots, max_jobs) bytes (8-byte aligned).
inline View view_at(void* base, int nkeys, int nslots, int max_jobs = 0) {
    const int mj = max_jobs > 0 ? max_jobs : nkeys;
    uint8_t* p = static_cast<uint8_t*>(base);
    View v;
    v.max_jobs = mj;
    v.cnt = reinterpret_cast<unsigned long long*>(p); p += static_cast<size_t>(C_N) * 8;
    v.arena_off = reinterpret_cast<uint64_t*>(p); p += static_cast<size_t>(nkeys) * 8;
    v.slot_of = reinterpret_cast<int32_t*>(p); p += static_cast<size_t>(nkeys) * 4;
    v.body_b = reinterpret_cast<const uint32_t*>(p); p += static_cast<size_t>(nkeys) * 4;
    v.tag = reinterpret_cast<int32_t*>(p); p += static_cast<size_t>(nslots) * 4;
    v.stamp = reinterpret_cast<uint32_t*>(p); p += static_cast<size_t>(nslots) * 4;
    v.clock = reinterpret_cast<uint32_t*>(p); p += 4;
    v.njob = reinterpret_cast<int32_t*>(p); p += 4;
    v.job_key = reinterpret_cast<int32_t*>(p); p += static_cast<size_t>(mj) * 4;
    v.job_slot = reinterpret_cast<int32_t*>(p);
    v.open = reinterpret_cast<uint32_t*>(p + static_cast<size_t>(mj) * 4);   // in the 64 spare bytes of dir_bytes
    return v;
}

ONE_PXC_HD inline uint8_t* at(uint8_t* base, uint64_t off) { return reinterpret_cast<uint8_t*>(reinterpret_cast<uintptr_t>(base) + static_cast<uintptr_t>(off)); }

// A flag word that the host and the card share: a read with acquire, a write with release. nap: the short wait of a poll.
ONE_PXC_HD inline uint32_t flag_get(const uint32_t* p) {
#if !defined(__CUDA_ARCH__) && defined(__GNUC__)
    return __atomic_load_n(p, __ATOMIC_ACQUIRE);
#else
    const uint32_t v = *static_cast<const volatile uint32_t*>(p);
#if defined(__CUDA_ARCH__)
    __threadfence_system();
#else
    std::atomic_thread_fence(std::memory_order_acquire);
#endif
    return v;
#endif
}
ONE_PXC_HD inline void flag_set(uint32_t* p, uint32_t v) {
#if !defined(__CUDA_ARCH__) && defined(__GNUC__)
    __atomic_store_n(p, v, __ATOMIC_RELEASE);
#else
#if defined(__CUDA_ARCH__)
    __threadfence_system();
#else
    std::atomic_thread_fence(std::memory_order_release);
#endif
    *static_cast<volatile uint32_t*>(p) = v;
#endif
}
ONE_PXC_HD inline void nap() {
#if !defined(__CUDA_ARCH__)
    std::this_thread::yield();
#elif __CUDA_ARCH__ >= 700
    __nanosleep(500);
#endif
}
ONE_PXC_HD inline void block_sync() {   // the threads of one block; the host test runs one thread a part
#if defined(__CUDA_ARCH__)
    __syncthreads();
#endif
}

// The open-visit rule of the code-1 slots: a victim has a stamp older than the oldest open visit. Both writes are card writes (steps a and f).
// A close of the oldest of 2 visits keeps its stamp until the last close: then fewer slots are victims, never a wrong one.
// slot_busy: this call stamped the slot (the parent rule), or an open visit can use it.
ONE_PXC_HD inline bool slot_busy(uint32_t stamp, uint32_t clk, uint32_t open_at) { return stamp == clk || (open_at != 0u && stamp >= open_at); }
ONE_PXC_HD inline void visit_open(const View& v, uint32_t stamp) {
    if (v.open[1]++ == 0u) v.open[0] = stamp;
}
ONE_PXC_HD inline void visit_close(const View& v) {
    if (v.open[1] != 0u && --v.open[1] == 0u) v.open[0] = 0u;
}

// One MoE call of layer `layer`: active[0..nact) = the experts with picks (k_ink_moe_bin tb.active). Returns the job count.
// ask != nullptr (step a of the token driver): an expert of the tier t_host is a host job, asked with rows[e] rows, and this call opens a visit.
template <class E>
ONE_PXC_HD int plan_call(const View& v, E* const* tabs, int layer, int ne, const int32_t* active, int nact, unsigned t1, int nslots, uint64_t slot_bytes,
                         int form = 0, Ask* ask = nullptr, unsigned t_host = 0, const int32_t* rows = nullptr) {   // one/pxcw-e2p: form 0 = lru (the parent rule)
    const uint32_t clk = ++(*v.clock);
    ++v.cnt[C_CALLS];
    const uint32_t open_at = v.open != nullptr ? v.open[0] : 0u;   // the stamp of the oldest open visit; 0 = none
    const int mj = v.max_jobs > 0 ? v.max_jobs : ne;
    int nj = 0;
    int npre = 0;   // one/pxcw-e2ppre
    int na = 0;     // the host jobs asked
    for (int i = 0; i < nact; ++i) {
        const int e = active[i];
        if (e < 0 || e >= ne) continue;
        E& x = tabs[layer][e];
        const int key = layer * ne + e;
        if (ask != nullptr && static_cast<unsigned>(x.tier) == t_host) {
            if (na < kMaxJobs) { ask->ask_key[na] = key; ask->ask_rows[na] = rows != nullptr ? rows[e] : 1; }
            ++na;
            continue;
        }
        if (static_cast<unsigned>(x.tier) != t1) continue;
        if (v.pre != nullptr && npre < mj) v.pre[static_cast<size_t>(layer) * (mj + 1) + 1 + npre++] = e;   // one/pxcw-e2ppre
        const int s = v.slot_of[key];
        if (s >= 0) { v.stamp[s] = clk; ++v.cnt[C_HIT]; continue; }
        const uint32_t nb = v.body_b[key];
        int best = -1;
        if (form >= 1 && nslots > 0) {   // one/pxcw-e2ppre: e2p and e2p-pre
          // one/pxcw-e2p: the E2P clock: the next slot from the hand that this call did not use
            int h = static_cast<int>(v.cnt[C_HAND] % static_cast<unsigned long long>(nslots));
            for (int t = 0; t < nslots; ++t) {
                const int q = h;
                h = (h + 1 == nslots) ? 0 : h + 1;
                if (!slot_busy(v.stamp[q], clk, open_at)) { best = q; break; }
            }
            v.cnt[C_HAND] = static_cast<unsigned long long>(h);
        } else {   // the parent LRU rule (form lru)
        for (int q = 0; q < nslots; ++q) {
            if (slot_busy(v.stamp[q], clk, open_at)) continue;
            if (best < 0 || v.stamp[q] < v.stamp[best]) best = q;
        }
        }   // one/pxcw-e2p
        if (best < 0 || nb == 0u || static_cast<uint64_t>(nb) > slot_bytes || nj >= mj) { ++v.cnt[C_SKIP]; continue; }
        const int old = v.tag[best];
        if (old >= 0) {
            tabs[old / ne][old % ne].body_off = v.arena_off[old];
            v.slot_of[old] = -1;
            ++v.cnt[C_EVICT];
        }
        v.arena_off[key] = x.body_off;
        v.slot_of[key] = best;
        v.tag[best] = key;
        v.stamp[best] = clk;
        v.job_key[nj] = key;
        v.job_slot[nj] = best;
        ++nj;
        ++v.cnt[C_MISS];
        v.cnt[C_BYTES] += nb;
    }
    if (v.pre != nullptr) v.pre[static_cast<size_t>(layer) * (mj + 1)] = npre;   // one/pxcw-e2ppre
    *v.njob = nj;
    if (ask != nullptr) {   // step a: the visit opens; the list is complete when asked holds the visit number
        visit_open(v, clk);
        ask->n_ask = na <= kMaxJobs ? na : -1;
        if (na != 0) flag_set(&ask->asked, clk);   // na == 0: the host is not woken (see Ask)
    }
    return nj;
}

// One range of nb bytes in 4 KiB chunks over the parts (the blocks of a copy kernel), 16 B units when both ends are aligned, else bytes.
ONE_PXC_HD inline void copy_range(uint8_t* dst0, const uint8_t* src0, uint64_t nb, int part, int nparts, int tid, int nthr) {
    const uint64_t nch = (nb + kChunk - 1) / kChunk;
    for (uint64_t c = static_cast<uint64_t>(part); c < nch; c += static_cast<uint64_t>(nparts)) {
        const uint64_t o = c * kChunk;
        const uint64_t n = (nb - o) < kChunk ? (nb - o) : kChunk;
        const uint8_t* s = src0 + o;
        uint8_t* d = dst0 + o;
        const bool al = ((reinterpret_cast<uintptr_t>(s) | reinterpret_cast<uintptr_t>(d)) & 15u) == 0u;
        const uint64_t n16 = al ? (n / 16) * 16 : 0;
        for (uint64_t i = static_cast<uint64_t>(tid) * 16; i < n16; i += static_cast<uint64_t>(nthr) * 16) {
            const uint64_t* a = reinterpret_cast<const uint64_t*>(s + i);
            uint64_t* b = reinterpret_cast<uint64_t*>(d + i);
            const uint64_t w0 = a[0], w1 = a[1];
            b[0] = w0;
            b[1] = w1;
        }
        for (uint64_t i = n16 + static_cast<uint64_t>(tid); i < n; i += static_cast<uint64_t>(nthr)) d[i] = s[i];
    }
}

// The copy jobs of the last plan_call: part `part` of `nparts` (a block), thread tid of nthr. base = the Section 4 base of the call.
// src_base (U6, the exact lane): the base of the cold bodies when it is not the Section 4 base (the pinned arena; the table offsets of a cold body are relative to it). nullptr = base.
ONE_PXC_HD inline void copy_part(uint8_t* base, const View& v, uint64_t slot_off0, uint64_t slot_bytes, int part, int nparts, int tid, int nthr, const uint8_t* src_base = nullptr) {
    const int nj = *v.njob;
    for (int j = 0; j < nj; ++j) {
        const int key = v.job_key[j];
        copy_range(at(base, slot_off0 + static_cast<uint64_t>(v.job_slot[j]) * slot_bytes), at(const_cast<uint8_t*>(src_base != nullptr ? src_base : base), v.arena_off[key]), v.body_b[key], part,
                   nparts, tid, nthr);
    }
}

// True = matrix r of job i is ready and good. Part 0 alone polls the host and writes seq (good) or ~seq (bad) to the card copy c; the others poll c.
ONE_PXC_HD inline bool pull_wait(const Ask* a, uint32_t* c, uint32_t seq, int i, int r, int part) {
    if (part == 0) {
        while (flag_get(&a->ready[i][r]) != seq && flag_get(&a->bad[i]) != seq) nap();
        const bool good = flag_get(&a->bad[i]) != seq;
        flag_set(c, good ? seq : ~seq);
        return good;
    }
    uint32_t x = flag_get(c);
    while (x != seq && x != ~seq) { nap(); x = flag_get(c); }
    return x == seq;
}

// One part (block) of the PULL of the visit a->asked: host job i -> host slot i, after the flags of the host. sh = block shared memory; dflag =
// kPullWords card words. A bad read, a bad count n_pull (< 0 or past the nhost slots: no job is copied or waited for), a matrix past its slot or
// n_ask < 0 sets failed. The last part sets done.
// n_ask == 0: the host has no job, was not woken (asked is not written) and is not waited for. n_ask > 0: the host MUST write n_pull, src[] and seq,
// also with n_pull == 0.
ONE_PXC_HD inline void pull_part(Ask* a, uint32_t* dflag, PullShared* sh, uint8_t* slot0, uint64_t slot_bytes, const Mats& m, int nhost,
                                 int part, int nparts, int tid, int nthr) {
    if (tid == 0) {
        sh->seq = flag_get(&a->asked);
        const int na = a->n_ask;   // the card wrote it in step a, before this kernel: no wait. No job asked, or too many asked: the host is not waited for.
        sh->n = 0;
        if (na < 0) flag_set(&a->failed, sh->seq);
        else if (na > 0) {
            if (part == 0) {
                while (flag_get(&a->seq) != sh->seq) nap();
                flag_set(&dflag[0], sh->seq);
            } else {
                while (flag_get(&dflag[0]) != sh->seq) nap();
            }
            sh->n = a->n_pull;
            if (sh->n < 0 || sh->n > nhost) { flag_set(&a->failed, sh->seq); sh->n = 0; }
        }
    }
    block_sync();
    const uint32_t seq = sh->seq;
    const int n = sh->n;
    for (int i = 0; i < n; ++i) {
        if (tid == 0) sh->src = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(a->src[i]));
        const uint64_t nb = a->nbytes[i];   // E8: the host wrote it before seq (the wait above): one range, bytes nb at the start of the body and of the slot; 0 = the 3 matrices of m
        for (int r = 0; r < 3; ++r) {
            const uint64_t moff = nb != 0u ? 0u : m.off[r];
            const uint64_t mby = nb != 0u ? (r == 0 ? nb : 0u) : m.bytes[r];
            if (tid == 0) sh->ok = pull_wait(a, &dflag[1 + 3 * i + r], seq, i, r, part) && sh->src != nullptr && mby <= slot_bytes &&
                                           moff <= slot_bytes - mby ? 1u : 0u;   // a source address 0, or a matrix past the slot (no wrap of off + bytes): bad
            block_sync();
            if (sh->ok != 0u) copy_range(slot0 + static_cast<uint64_t>(i) * slot_bytes + moff, sh->src + moff, mby, part, nparts, tid, nthr);
            else if (tid == 0) flag_set(&a->failed, seq);
            block_sync();   // every thread has read sh before tid 0 writes it again
        }
    }
    block_sync();
    if (tid != 0) return;
    uint32_t* last = &dflag[kPullWords - 1];
#if defined(__CUDA_ARCH__)
    __threadfence();
    const uint32_t before = atomicAdd(last, 1u);
#else
    const uint32_t before = reinterpret_cast<std::atomic<uint32_t>*>(last)->fetch_add(1u, std::memory_order_acq_rel);
#endif
    if (before == static_cast<uint32_t>(nparts - 1)) { *last = 0u; flag_set(&a->done, seq); }
}

// The host part of the host-job step (rule 4 of CORE-REDESIGN-14dec.md section 10.4; step c of driver A for the bodies of the host set), one implementation for every family.
// It answers the visit that the card asked (a->asked, a->n_ask, a->ask_key[]): src_of(key, &bytes) gives the pinned source of the body of key and its bytes (nullptr or 0 bytes = the read failed).
// For each job the host writes src, nbytes and the 3 ready flags (or the bad flag), then n_pull, then seq (the PULL waits for seq). A visit that asked nothing (n_ask == 0, the host was not woken) writes nothing.
// n_ask < 0 (more than kMaxJobs asked): nothing is answered (the PULL fails the step by itself and does not wait). More jobs than host slots: n_pull = n_ask, so the PULL fails the step (a fault, no copy).
// Returns the jobs whose read failed.
template <class Src>
inline int host_serve(Ask* a, int nhost, Src src_of) {
    const int na = a->n_ask;
    if (na <= 0) return 0;
    const uint32_t seq = flag_get(&a->asked);
    const int n = na < kMaxJobs ? na : kMaxJobs;
    int bad = 0;
    for (int i = 0; i < n && i < nhost; ++i) {
        uint64_t nb = 0;
        const uint8_t* s = src_of(a->ask_key[i], &nb);
        if (s == nullptr || nb == 0u || nb > 0xFFFFFFFFull) {
            a->src[i] = 0u;
            a->nbytes[i] = 0u;
            flag_set(&a->bad[i], seq);
            ++bad;
            continue;
        }
        a->src[i] = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(s));
        a->nbytes[i] = static_cast<uint32_t>(nb);
        for (int r = 0; r < 3; ++r) flag_set(&a->ready[i][r], seq);
    }
    a->n_pull = na;
    flag_set(&a->seq, seq);
    return bad;
}

// After the copy: each job's table entry points at its slot.
template <class E>
ONE_PXC_HD void commit(const View& v, E* const* tabs, int ne, uint64_t slot_off0, uint64_t slot_bytes) {
    const int nj = *v.njob;
    for (int j = 0; j < nj; ++j) {
        const int key = v.job_key[j];
        tabs[key / ne][key % ne].body_off = slot_off0 + static_cast<uint64_t>(v.job_slot[j]) * slot_bytes;
    }
    *v.njob = 0;
}

// After a host upload of the table of `layer`: its slots are free. Returns the slots freed.
ONE_PXC_HD inline int drop_layer(const View& v, int layer, int ne, int nslots) {
    int n = 0;
    for (int s = 0; s < nslots; ++s) {
        const int k = v.tag[s];
        if (k < 0 || k / ne != layer) continue;
        v.slot_of[k] = -1;
        v.tag[s] = -1;
        v.stamp[s] = 0;
        ++n;
    }
    return n;
}

// The layers of keys[0..n) as a mask: key = layer * ne + expert.
inline uint64_t layer_mask(const int* keys, int n, int ne) {
    uint64_t m = 0;
    for (int i = 0; i < n; ++i)
        if (keys[i] >= 0 && ne > 0 && keys[i] / ne < 64) m |= 1ull << (keys[i] / ne);
    return m;
}

// Before a release (all layers), or before a mover publish writes entries (layer_mask of its keys): each staged entry of a layer in the mask gets
// its arena offset back and its slot is free. Then the host can write any entry of the layer and no entry is left on a free slot. Returns the count.
template <class E>
ONE_PXC_HD int restore_all(const View& v, E* const* tabs, int ne, int nslots, uint64_t mask = ~0ull) {
    int n = 0;
    for (int s = 0; s < nslots; ++s) {
        const int k = v.tag[s];
        if (k < 0 || ((mask >> (k / ne)) & 1ull) == 0u) continue;
        tabs[k / ne][k % ne].body_off = v.arena_off[k];
        v.slot_of[k] = -1;
        v.tag[s] = -1;
        v.stamp[s] = 0;
        ++n;
    }
    return n;
}

// ---- U6 (INK-TOKEN): the exact lane of Inkling2, the single-visit form (CORE-REDESIGN-14dec.md row U6 and step e; ESC-EVE-14dec.md section 6).
// The cold bodies (tier t_cold) of ONE call are copied into slots, their table entries point at the slots and run as card entries (tier t_card) for ONE dispatch, and exact_give writes the
// old entries back after it. The form keeps no body between calls (no hit, no victim) and writes table entries, so it is allowed ONLY with 1 open visit: a call with a visit open is
// refused and counted as a fault. A cold pick that gets no job (a body of 0 bytes, a body larger than a slot) is a fault too: its expert would run as nothing (the kernels skip tier t_cold).
// The fault count is a word in mapped pinned host memory (fault): the card writes it, the host reads it after the step (Stage::exact_faults).
template <class E>
struct ExactSave {
    int32_t n;           // the jobs of the open visit
    uint32_t opened;     // 1 = a visit that exact_plan opened is open
    uint32_t refused;    // 1 = the last exact_plan was refused; its exact_give does nothing
    uint32_t failed;     // 1 = the last visit had a cold pick with no job
    uint32_t* fault;     // the mapped word of the fault count (the card address)
    int32_t key[kMaxJobs];
    E saved[kMaxJobs];   // the whole entry before the visit (the stage has one slot for each pick of the family: at most kMaxJobs)
};
ONE_PXC_HD inline void fault_add(uint32_t* p) {
    if (p != nullptr) flag_set(p, flag_get(p) + 1u);
}
// The faults of the host side (a failed cold read of the window path, a call that the stage cannot serve): one count for the process, and one FAULT line.
inline std::atomic<unsigned long long>& host_faults() { static std::atomic<unsigned long long> n{0}; return n; }
inline void fault_note(const char* why) {
    host_faults().fetch_add(1);
    std::fprintf(stderr, "[one-pxcw] {\"tp\":\"FAULT\",\"why\":\"%s\"}\n", why);
}
// Step a for the exact lane: plan the cold picks (plan_call, the lru rule, no ask), save their entries, write the entries (slot address, tier t_card), open the visit.
// slot_off0: the offset of slot 0 from the Section 4 base. Returns the jobs, -1 = refused.
template <class E>
ONE_PXC_HD int exact_plan(const View& v, ExactSave<E>* sv, E* const* tabs, int layer, int ne, const int32_t* picks, int npick, unsigned t_cold, unsigned t_card, int nslots,
                          uint64_t slot_off0, uint64_t slot_bytes) {
    if (v.open[1] != 0u) {   // a visit is open: the single-visit form is not allowed
        sv->refused = 1u;
        *v.njob = 0;
        fault_add(sv->fault);
        return -1;
    }
    sv->refused = 0u;
    sv->failed = 0u;
    const unsigned long long skip0 = v.cnt[C_SKIP];
    const int nj = plan_call<E>(v, tabs, layer, ne, picks, npick, t_cold, nslots, slot_bytes);
    int n = 0;
    for (int j = 0; j < nj && n < kMaxJobs; ++j) {
        const int key = v.job_key[j];
        E& x = tabs[key / ne][key % ne];
        sv->key[n] = key;
        sv->saved[n] = x;
        ++n;
        x.body_off = slot_off0 + static_cast<uint64_t>(v.job_slot[j]) * slot_bytes;
        x.tier = static_cast<decltype(x.tier)>(t_card);
    }
    sv->n = n;
    if (v.cnt[C_SKIP] != skip0 || n != nj) {
        sv->failed = 1u;
        fault_add(sv->fault);
    }
    visit_open(v, *v.clock);
    sv->opened = 1u;
    return n;
}
// Step f for the exact lane, after the dispatch: the entries get their old contents back (every field), the slots are free, the visit closes. The close of a refused visit does nothing.
template <class E>
ONE_PXC_HD void exact_give(const View& v, ExactSave<E>* sv, E* const* tabs, int ne, int nslots) {
    if (sv->refused != 0u) { sv->refused = 0u; return; }
    if (sv->opened == 0u) return;
    for (int j = 0; j < sv->n; ++j) {
        const int key = sv->key[j];
        tabs[key / ne][key % ne] = sv->saved[j];
        v.slot_of[key] = -1;
    }
    for (int s = 0; s < nslots; ++s) { v.tag[s] = -1; v.stamp[s] = 0u; }
    sv->n = 0;
    sv->opened = 0u;
    visit_close(v);
}

}  // namespace one_pxc
