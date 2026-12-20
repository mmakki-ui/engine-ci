// engine/src/inkling2/cuda/ink_d2pf.cuh - ink/d2pf v2 (lever D2PF, class A): the D2 card prefetch of tier-1 experts. ASD-STE100.
// Host-side CUDA runtime calls only: 0 new kernels, 0 changed kernels. The policy is ../../one/core/one_prefetch.hpp (Layer 1).
// Slots: [0, n_own) in the own pool (slack: InkE2::make_in counts its bytes as free and on_step frees it before a move);
//        [n_own, n_own + n_borrow) in the two T1STAGE stage buffers, used only in write steps: a loan in the one ledger of the card
//        buffers (core/one_lend.hpp) that goes back before a read chunk (bind_borrow(nullptr, ...)).
// A device row of a layer is always m.e2_hexp now + the resident D2 slots of that layer (row_build), never an old copy.
#pragma once

#include "ink_cuda.cuh"
#include "ink_moe_fp4_sm120.cuh"
#include "ink_hybrid.cuh"
#include "../ink_one_rows.hpp"
#include "../ink_trace.h"   // freemem_grant, freemem_return: the one ledger of the card buffers (core/one_lend.hpp)
#include "../../one/opt/one_prefetch.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_runtime.h>
#include <string>
#include <vector>

namespace strata::ink {

struct InkD2Pf {
    static constexpr int kMinSlots = 4;
    static constexpr size_t kGran = static_cast<size_t>(2) << 20;   // the pool is a multiple of 2 MiB (ink_e2_plan.hpp:32)

    bool ready = false;
    bool noroom_said = false;
    bool run_said = false;
    bool in_flight = false;
    size_t loan_b = 0;        // the bytes of the T1STAGE loan in the ledger (loan_note); 0 = none

    uint8_t*      d_pool = nullptr;
    size_t        pool_b = 0;            // the cudaMalloc size of d_pool (0: no own pool)
    size_t        slot_stride = 0;
    int           n_own = 0;
    int           n_borrow = 0;          // the slot count that the T1STAGE buffers can hold
    int           n_slots = 0;
    int           n_phys = 0;
    int           n_experts = 0;
    long long     fail_gen = -1;
    std::vector<uint8_t*>     slot_ptr;  // [n_slots]; nullptr = the slot memory is not there now
    std::vector<InkExpertDev> slot_desc; // [n_slots]; the row entry of the resident key

    cudaStream_t  d2_st = nullptr;
    cudaEvent_t   ev_step_done = nullptr;
    cudaEvent_t   ev_ready = nullptr;

    InkExpertDev* h_tab_pin = nullptr;   // pinned [n_phys * n_experts]: the rows that the D2 stream writes
    size_t        tab_pin_b = 0;         // F14: the bytes of h_tab_pin in the pin ledger (ink_e2::pin_reserve)
    long long     rc_drop_b = -1;        // F13: the free-memory drop of the count buffer at init (the runner sets it; -1 = not measured)
    long long     obj_drop_b = -1;       // F13: the free-memory drop of the stream, the events and the row table at the last pool start
    long long     obj_drop_max = -1;     // F13: the largest obj_drop_b of all pool starts (STAT obj_b_max)
    one_d2_cache_t cache{};

    std::vector<uint32_t> rc_prev;       // a private snapshot of ink_h1_rc_pin (T10 / T12 keep ink_h1_rc_prev)
    std::vector<uint32_t> step_delta;    // [n_phys * n_experts]
    std::vector<uint8_t>  t1_mask;       // [n_phys * n_experts]

    long long     copied_bytes = 0;
    long long     check_ok = 0;
    long long     late = 0;              // the verify found the D2 copies not done (it waited on the GPU)
    long long     lends = 0;             // the T1STAGE slots given back with a key in them
    long long     keys_lines = 0;
    bool          seed_fired = false;

    static uint64_t fnv1a_bytes(const uint8_t* p, size_t n) noexcept {
        uint64_t h = 14695981039346656037ull;
        for (size_t i = 0; i < n; ++i) { h ^= static_cast<uint64_t>(p[i]); h *= 1099511628211ull; }
        return h;
    }

    size_t slack_bytes() const noexcept { return ready ? pool_b : 0; }

    // The row of layer il into h_tab_pin: m.e2_hexp now, then the D2 entry of each resident slot of that layer.
    void row_build(int il, const std::vector<InkExpertDev>& e2_hexp) noexcept {
        const size_t off = static_cast<size_t>(il) * static_cast<size_t>(n_experts);
        std::memcpy(h_tab_pin + off, e2_hexp.data() + off, static_cast<size_t>(n_experts) * sizeof(InkExpertDev));
        for (int s = 0; s < n_slots; ++s) {
            const int k = cache.slots[s].key;
            if (k >= 0 && k / n_experts == il) h_tab_pin[k] = slot_desc[static_cast<size_t>(s)];
        }
    }
    void row_upload_sync(InkExpertDev* const* d_experts, int il) noexcept {
        const size_t off = static_cast<size_t>(il) * static_cast<size_t>(n_experts);
        if (d_experts[il] != nullptr)
            (void)cudaMemcpy(d_experts[il], h_tab_pin + off, static_cast<size_t>(n_experts) * sizeof(InkExpertDev), cudaMemcpyHostToDevice);
    }

    void release_pool_only() noexcept {
        if (d2_st) (void)cudaStreamSynchronize(d2_st);
        in_flight = false;
        loan_note(0);   // (the borrowed slots go with the pool)
        if (d_pool) { cudaFree(d_pool); d_pool = nullptr; }
        if (h_tab_pin) { cudaFreeHost(h_tab_pin); h_tab_pin = nullptr; }
        if (tab_pin_b > 0) { ink_trace::pin_release(static_cast<long long>(tab_pin_b)); tab_pin_b = 0; }   // F14
        if (ev_step_done) { cudaEventDestroy(ev_step_done); ev_step_done = nullptr; }
        if (ev_ready) { cudaEventDestroy(ev_ready); ev_ready = nullptr; }
        if (d2_st) { cudaStreamDestroy(d2_st); d2_st = nullptr; }
        one_d2_free(&cache);
        slot_ptr.clear();
        slot_desc.clear();
        pool_b = 0;
        n_slots = n_own = n_borrow = 0;
        slot_stride = 0;
        ready = false;
        (void)cudaGetLastError();
    }

    void free_all() noexcept {
        if (run_said || cache.stats.steps > 0) {
            const double hp = cache.stats.t1_picks > 0
                ? (100.0 * static_cast<double>(cache.stats.d2_hits) / static_cast<double>(cache.stats.t1_picks)) : 0.0;
            std::fprintf(stderr,
                "[ink-d2pf] {\"v\":2,\"seq\":2,\"tp\":\"STAT\",\"steps\":%llu,\"t1_picks\":%llu,\"d2_hits\":%llu,\"hit_pct\":%.2f,"
                "\"copies\":%llu,\"copied_mib\":%.1f,\"evictions\":%llu,\"late\":%lld,\"lend\":%lld,\"keys_lines\":%lld,\"check_ok\":%lld,"
                "\"rc_b\":%lld,\"obj_b_max\":%lld}\n",
                static_cast<unsigned long long>(cache.stats.steps), static_cast<unsigned long long>(cache.stats.t1_picks),
                static_cast<unsigned long long>(cache.stats.d2_hits), hp, static_cast<unsigned long long>(cache.stats.copies),
                static_cast<double>(copied_bytes) / 1048576.0, static_cast<unsigned long long>(cache.stats.evictions), late, lends,
                keys_lines, check_ok, rc_drop_b, obj_drop_max);
        }
        release_pool_only();
        rc_prev.clear();
        step_delta.clear();
        t1_mask.clear();
    }

    void wait_ready(cudaStream_t st) noexcept {
        if (!ready || !in_flight || !ev_ready) return;
        if (cudaEventQuery(ev_ready) == cudaErrorNotReady) ++late;
        (void)cudaGetLastError();
        INK_CK(cudaStreamWaitEvent(st, ev_ready, 0));
        in_flight = false;
    }

    // Canonical rows for every resident slot; empty all slots; optionally free the pool (E2 needs the bytes).
    void flush(InkExpertDev* const* d_experts, const std::vector<InkExpertDev>& e2_hexp, int phys_n, int exp_n, bool release_pool) noexcept {
        if (!ready) {
            if (release_pool) fail_gen = -1;
            return;
        }
        if (d2_st) (void)cudaStreamSynchronize(d2_st);
        in_flight = false;
        std::vector<uint8_t> dirty(static_cast<size_t>(phys_n), 0u);
        for (int s = 0; s < n_slots; ++s) {
            const int k = cache.slots[s].key;
            if (k >= 0 && k < phys_n * exp_n) dirty[static_cast<size_t>(k / exp_n)] = 1u;
        }
        one_d2_flush_slots(&cache);
        if (!e2_hexp.empty() && d_experts != nullptr)
            for (int il = 0; il < phys_n; ++il) if (dirty[static_cast<size_t>(il)]) { row_build(il, e2_hexp); row_upload_sync(d_experts, il); }
        if (release_pool) {
            release_pool_only();
            fail_gen = -1;
        }
    }

    // The loan of the T1STAGE buffers in the one ledger of the card buffers (core/one_lend.hpp, through ink_trace::freemem_ledger). It holds
    // the bytes of the bound slots only (MOVES-NEON-r0 F-LN-2): a new size returns the loan and takes it again; 0 = no slot lies in them.
    void loan_note(size_t bytes) noexcept {
        if (bytes == loan_b) return;
        if (loan_b != 0) ink_trace::freemem_return("ink-d2pf-t1stage");
        if (bytes != 0) ink_trace::freemem_grant("ink-d2pf-t1stage", bytes);
        loan_b = bytes;
    }

    // The borrowed slots [n_own, n_slots). With hy (a write step) each takes its place in the T1STAGE buffers when they exist (a changed address
    // empties the slot first). With nullptr (before a read chunk) every one goes back to T1STAGE: its key leaves (the canonical row) and the slot
    // stays disabled until the next write step binds it again.
    void bind_borrow(const InkHybridEngine* hy, InkExpertDev* const* d_experts, const std::vector<InkExpertDev>& e2_hexp) noexcept {
        if (!ready || n_borrow == 0) return;
        const int per = (hy != nullptr && hy->t1s_ready) ? static_cast<int>(hy->t1s_bytes / slot_stride) : 0;
        std::vector<uint8_t> dirty(static_cast<size_t>(n_phys), 0u);
        bool synced = false;
        for (int j = 0; j < n_borrow; ++j) {
            const int s = n_own + j;
            const int b = j / std::max(1, n_borrow / 2), i = j % std::max(1, n_borrow / 2);
            uint8_t* want = (hy != nullptr && hy->t1s_ready && b < 2 && i < per && hy->t1s_stage[b] != nullptr)
                                ? hy->t1s_stage[b] + static_cast<size_t>(i) * slot_stride : nullptr;
            if (want == slot_ptr[static_cast<size_t>(s)]) continue;
            if (!synced) {   // the D2 copies and (in a write step) the last T1STAGE copies are done before a slot changes its memory
                if (d2_st) (void)cudaStreamSynchronize(d2_st);
                if (hy != nullptr && hy->t1s_st) (void)cudaStreamSynchronize(hy->t1s_st);
                in_flight = false;
                synced = true;
            }
            const int k = one_d2_evict_slot(&cache, s);   // a key at the old address leaves the slot (its row goes canonical)
            (void)one_d2_set_slot_enabled(&cache, s, want != nullptr ? 1 : 0);
            if (k >= 0) { dirty[static_cast<size_t>(k / n_experts)] = 1u; if (hy == nullptr) ++lends; }
            slot_ptr[static_cast<size_t>(s)] = want;
        }
        if (!e2_hexp.empty() && d_experts != nullptr)
            for (int il = 0; il < n_phys; ++il) if (dirty[static_cast<size_t>(il)]) { row_build(il, e2_hexp); row_upload_sync(d_experts, il); }
        size_t bound = 0;   // the borrowed slots that lie in the stage buffers
        for (int s = n_own; s < n_slots; ++s) bound += slot_ptr[static_cast<size_t>(s)] != nullptr ? 1u : 0u;
        loan_note(bound * slot_stride);
    }

    bool ensure_pool(size_t max_exp_bytes, int phys_n, int exp_n, size_t n_t1, const std::vector<InkExpertDev>& e2_hexp,
                     const InkHybridEngine& hy) noexcept {
        if (ready) return true;
        const long long gen = static_cast<long long>(n_t1);
        if (gen == fail_gen || max_exp_bytes == 0 || phys_n <= 0 || exp_n <= 0) return false;
        const size_t stride = (max_exp_bytes + 4095ull) & ~4095ull;
        const size_t cap_b = static_cast<size_t>(ink_trace::d2pf_mb()) << 20;
        size_t vf = 0, vt = 0;
        if (cudaMemGetInfo(&vf, &vt) != cudaSuccess) { (void)cudaGetLastError(); return false; }
        const long long floor_b = ink_one_rows::floor_bytes();
        const long long t1s_reserve = (ink_trace::t1stage() > 0 && !hy.t1s_ready) ? static_cast<long long>(InkHybridEngine::t1s_need(max_exp_bytes)) : 0;
        const long long avail_b = static_cast<long long>(vf) - floor_b - t1s_reserve;
        const int per_buf = ink_trace::t1stage() > 0 ? static_cast<int>(InkHybridEngine::t1s_size(max_exp_bytes) / stride) : 0;
        const int borrow = 2 * per_buf;
        int own = 0;
        size_t pb = 0;
        for (int n = static_cast<int>(cap_b / stride); n >= 1; --n) {   // the most own slots whose 2 MiB-rounded pool fits the slack
            const size_t b = (static_cast<size_t>(n) * stride + kGran - 1) / kGran * kGran;
            if (avail_b > 0 && static_cast<long long>(b) <= avail_b && b <= cap_b + kGran) { own = n; pb = b; break; }
        }
        if (own + borrow < kMinSlots) {
            fail_gen = gen;
            if (!noroom_said) {
                noroom_said = true;
                std::fprintf(stderr, "[ink-d2pf] {\"v\":2,\"seq\":1,\"tp\":\"NOROOM\",\"free_mib\":%.1f,\"floor_mib\":%.1f,\"t1s_reserve_mib\":%.1f,"
                             "\"own\":%d,\"borrow\":%d}\n", static_cast<double>(vf) / 1048576.0, static_cast<double>(floor_b) / 1048576.0,
                             static_cast<double>(t1s_reserve) / 1048576.0, own, borrow);
            }
            return false;
        }
        const size_t tab_b = static_cast<size_t>(phys_n) * static_cast<size_t>(exp_n) * sizeof(InkExpertDev);
        bool ok = true;
        if (own > 0) ok = ok && (cudaMalloc(&d_pool, pb) == cudaSuccess);
        ok = ok && ink_trace::pin_reserve(static_cast<long long>(tab_b));   // F14: the pin ledger (one_huge.hpp)
        if (ok) tab_pin_b = tab_b;
        ok = ok && (cudaHostAlloc(reinterpret_cast<void**>(&h_tab_pin), tab_b, cudaHostAllocDefault) == cudaSuccess);
        ok = ok && (cudaStreamCreateWithFlags(&d2_st, cudaStreamNonBlocking) == cudaSuccess);
        ok = ok && (cudaEventCreateWithFlags(&ev_step_done, cudaEventDisableTiming) == cudaSuccess);
        ok = ok && (cudaEventCreateWithFlags(&ev_ready, cudaEventDisableTiming) == cudaSuccess);
        long long odrop = -1;   // F13: the card bytes of the D2 objects outside the slack pool (the pool bytes taken out)
        if (ok) {
            size_t vf2 = 0, vt2 = 0;
            if (cudaMemGetInfo(&vf2, &vt2) == cudaSuccess)
                odrop = static_cast<long long>(vf) - static_cast<long long>(vf2) - static_cast<long long>(own > 0 ? pb : 0);
            else (void)cudaGetLastError();
        }
        const one_d2_cfg_t cfg = one_d2_default_cfg(phys_n, exp_n, own + borrow, ink_trace::d2pf_step(), ONE_D2_POLICY_EWMA);
        ok = ok && (one_d2_init(&cache, &cfg) != 0);
        if (!ok) {
            release_pool_only();
            fail_gen = gen;
            return false;
        }
        pool_b = own > 0 ? pb : 0;
        slot_stride = stride;
        n_own = own;
        n_borrow = borrow;
        n_slots = own + borrow;
        n_phys = phys_n;
        n_experts = exp_n;
        slot_ptr.assign(static_cast<size_t>(n_slots), nullptr);
        slot_desc.assign(static_cast<size_t>(n_slots), InkExpertDev{});
        for (int s = 0; s < n_own; ++s) slot_ptr[static_cast<size_t>(s)] = d_pool + static_cast<size_t>(s) * stride;
        for (int s = n_own; s < n_slots; ++s) (void)one_d2_set_slot_enabled(&cache, s, 0);   // bound in a write step (bind_borrow)
        std::memcpy(h_tab_pin, e2_hexp.data(), tab_b);
        step_delta.assign(static_cast<size_t>(phys_n * exp_n), 0u);
        t1_mask.assign(static_cast<size_t>(phys_n * exp_n), 0u);
        ready = true;
        obj_drop_b = odrop;
        if (odrop > obj_drop_max) obj_drop_max = odrop;
        if (!run_said) {
            run_said = true;
            std::fprintf(stderr,
                "[ink-d2pf] {\"v\":2,\"seq\":0,\"tp\":\"RUN\",\"own\":%d,\"borrow\":%d,\"pool_mib\":%.1f,\"stride_kib\":%.1f,\"step_cap\":%d,"
                "\"policy\":0,\"off_t1\":%zu,\"keys\":%d,\"check\":%d,\"seed\":%d,\"rc_b\":%lld,\"obj_b\":%lld}\n",
                n_own, n_borrow, static_cast<double>(pool_b) / 1048576.0, static_cast<double>(stride) / 1024.0, ink_trace::d2pf_step(), n_t1,
                ink_trace::d2pf_keys(), ink_trace::d2pf_check() ? 1 : 0, ink_trace::d2pf_seed(), rc_drop_b, obj_drop_b);
        }
        return true;
    }

    void keys_line(int n_keys, int exp_n, const int32_t* tok, int n_tok, int p0, unsigned long long hits) noexcept {
        const int mode = ink_trace::d2pf_keys();
        std::string s;
        s.reserve(4096);
        char b[192];   // the longest head: 64 characters + 4 numbers of at most 20 digits
        std::snprintf(b, sizeof(b), "{\"v\":2,\"tp\":\"KEYS\",\"n\":%llu,\"p0\":%d,\"M\":%d,\"hit\":%llu,\"tok\":[",
                      static_cast<unsigned long long>(cache.stats.steps), p0, n_tok, hits);
        s += b;
        for (int i = 0; i < n_tok && tok != nullptr; ++i) { std::snprintf(b, sizeof(b), i ? ",%d" : "%d", static_cast<int>(tok[i])); s += b; }
        s += "],\"k\":[";
        bool first = true;
        for (int k = 0; k < n_keys; ++k) {
            const uint32_t d = step_delta[static_cast<size_t>(k)];
            if (d == 0u) continue;
            const int el = t1_mask[static_cast<size_t>(k)] ? 1 : 0;
            if (mode == 1 && !el) continue;
            std::snprintf(b, sizeof(b), first ? "[%d,%u,%d,%d]" : ",[%d,%u,%d,%d]", k, d, el, cache.key_to_slot[k] >= 0 ? 1 : 0);
            s += b;
            first = false;
        }
        s += "]}";
        (void)exp_n;
        std::fprintf(stderr, "[ink-d2pf] %s\n", s.c_str());
        ++keys_lines;
    }

    template <typename VisitToPhys>
    void after_step(cudaStream_t main_st, const uint8_t* d_sec4, InkExpertDev* const* d_experts, const std::vector<InkExpertDev>& e2_hexp,
                    const InkHybridEngine& hy, int phys_n, int exp_n, int core_start, int core_end, size_t max_exp_bytes, size_t n_t1,
                    const uint32_t* rc_pin, size_t rc_n, int n_visits, int n_exp_const, VisitToPhys visit_to_phys,
                    const int32_t* tok, int n_tok, int p0) noexcept {
        const std::vector<InkHostExpertMeta>& host_meta = hy.host_meta;
        const std::vector<uint8_t>& e2_tier = hy.e2_tier;
        if (e2_hexp.empty() || d_sec4 == nullptr || d_experts == nullptr || rc_pin == nullptr) return;
        if (!ensure_pool(max_exp_bytes, phys_n, exp_n, n_t1, e2_hexp, hy)) return;
        bind_borrow(&hy, d_experts, e2_hexp);

        // 1. The picks of this step from the private snapshot (planes 0 = decode, 1 = verify; plane 2 = read is not used)
        if (rc_prev.size() != rc_n) {
            rc_prev.assign(rc_pin, rc_pin + rc_n);
            return;   // the first step makes the snapshot
        }
        std::fill(step_delta.begin(), step_delta.end(), 0u);
        const int n_keys = phys_n * exp_n;
        for (int p = 0; p < 3; ++p) {
            for (int v = 0; v < n_visits; ++v) {
                const int il = visit_to_phys(v);
                const size_t base_i = (static_cast<size_t>(p) * static_cast<size_t>(n_visits) + static_cast<size_t>(v)) * static_cast<size_t>(n_exp_const);
                for (int e = 0; e < exp_n; ++e) {
                    const size_t idx = base_i + static_cast<size_t>(e);
                    if (idx >= rc_n) break;
                    const uint32_t cur = rc_pin[idx];
                    const uint32_t d = cur - rc_prev[idx];
                    rc_prev[idx] = cur;
                    if (p < 2 && d > 0u && il >= 0 && il < phys_n) step_delta[static_cast<size_t>(il * exp_n + e)] += d;
                }
            }
        }

        // 2. The off-card mask (1x layers only)
        for (int k = 0; k < n_keys; ++k) {
            const int il = k / exp_n;
            const bool is_1x = (il < core_start || il >= core_end);
            const size_t uk = static_cast<size_t>(k);
            t1_mask[uk] = (is_1x && uk < e2_tier.size() && e2_tier[uk] == 1u && uk < host_meta.size() && host_meta[uk].body != nullptr &&
                           static_cast<size_t>(host_meta[uk].body_bytes) <= slot_stride) ? 1u : 0u;
        }

        // 3. Observe and plan (Layer 1)
        const unsigned long long h0 = cache.stats.d2_hits;
        one_d2_observe(&cache, step_delta.data(), t1_mask.data());
        if (ink_trace::d2pf_keys() > 0) keys_line(n_keys, exp_n, tok, n_tok, p0, cache.stats.d2_hits - h0);
        const int32_t plan_cap = cache.cfg.step_budget > 0 ? cache.cfg.step_budget : 1;
        std::vector<one_d2_plan_item_t> plan(static_cast<size_t>(plan_cap));
        const int32_t np = one_d2_plan(&cache, plan.data(), plan_cap);
        if (np <= 0) return;

        // 4. The D2 stream after the step: body copies (pinned arena -> slot), then the rows (now + resident slots), then ev_ready
        INK_CK(cudaEventRecord(ev_step_done, main_st));
        INK_CK(cudaStreamWaitEvent(d2_st, ev_step_done, 0));
        const int seed = ink_trace::d2pf_seed();
        std::vector<uint8_t> dirty(static_cast<size_t>(phys_n), 0u);
        int stale_key = -1;
        for (int32_t i = 0; i < np; ++i) {
            const one_d2_plan_item_t& it = plan[i];
            if (it.old_key >= 0 && it.old_key < n_keys) {
                if (seed == 2 && !seed_fired) { seed_fired = true; stale_key = it.old_key; }   // SEED 2: the evicted row stays tier 0
                dirty[static_cast<size_t>(it.old_layer)] = 1u;
            }
            const InkHostExpertMeta& hm = host_meta[static_cast<size_t>(it.new_key)];
            uint8_t* dst = slot_ptr[static_cast<size_t>(it.slot)];
            INK_CK(cudaMemcpyAsync(dst, hm.body, hm.body_bytes, cudaMemcpyHostToDevice, d2_st));
            copied_bytes += static_cast<long long>(hm.body_bytes);
            if (seed == 1 && !seed_fired && hm.body_bytes > 0) {   // SEED 1: one byte of the slot changes after the copy
                seed_fired = true;
                static uint8_t s_seed1_bad = 0;
                s_seed1_bad = static_cast<uint8_t>(static_cast<const uint8_t*>(hm.body)[0] ^ 0xFFu);
                INK_CK(cudaMemcpyAsync(dst, &s_seed1_bad, 1, cudaMemcpyHostToDevice, d2_st));
            }
            InkExpertDev desc = e2_hexp[static_cast<size_t>(it.new_key)];
            desc.tier = 0;
            uint64_t boff = static_cast<uint64_t>(reinterpret_cast<intptr_t>(dst) - reinterpret_cast<intptr_t>(d_sec4));
            if (seed == 3 && !seed_fired) { seed_fired = true; boff += 4096ull; }   // SEED 3: a bad body_off
            desc.body_off = boff;
            slot_desc[static_cast<size_t>(it.slot)] = desc;
            dirty[static_cast<size_t>(it.new_layer)] = 1u;
        }
        for (int il = 0; il < phys_n; ++il) {
            if (!dirty[static_cast<size_t>(il)] || d_experts[il] == nullptr) continue;
            row_build(il, e2_hexp);
            if (stale_key >= 0 && stale_key / exp_n == il) {   // SEED 2: the evicted key keeps a card entry (tier 0, its old slot)
                h_tab_pin[stale_key].tier = 0;
            }
            const size_t off = static_cast<size_t>(il) * static_cast<size_t>(exp_n);
            INK_CK(cudaMemcpyAsync(d_experts[il], h_tab_pin + off, static_cast<size_t>(exp_n) * sizeof(InkExpertDev), cudaMemcpyHostToDevice, d2_st));
        }
        INK_CK(cudaEventRecord(ev_ready, d2_st));
        in_flight = true;

        // 5. INK_D2PF_CHECK=1: an independent readback of each copy (slot bytes, live row, evicted row)
        if (ink_trace::d2pf_check()) {
            INK_CK(cudaStreamSynchronize(d2_st));
            in_flight = false;
            std::vector<uint8_t> rb;
            std::vector<InkExpertDev> dtab(static_cast<size_t>(exp_n));
            for (int32_t i = 0; i < np; ++i) {
                const one_d2_plan_item_t& it = plan[i];
                const InkHostExpertMeta& hm = host_meta[static_cast<size_t>(it.new_key)];
                const uint8_t* dst = slot_ptr[static_cast<size_t>(it.slot)];
                rb.resize(hm.body_bytes);
                INK_CK(cudaMemcpy(rb.data(), dst, hm.body_bytes, cudaMemcpyDeviceToHost));
                const uint64_t h_src = fnv1a_bytes(static_cast<const uint8_t*>(hm.body), hm.body_bytes);
                const uint64_t h_dst = fnv1a_bytes(rb.data(), hm.body_bytes);
                if (h_src != h_dst) {
                    std::fprintf(stderr, "[ink-d2pf] MISMATCH slot=%d key=%d bytes=%zu src=%016llx dst=%016llx\n", it.slot, it.new_key,
                                 static_cast<size_t>(hm.body_bytes), static_cast<unsigned long long>(h_src), static_cast<unsigned long long>(h_dst));
                    std::fflush(stderr);
                    ::strata::ink::ink_fatal_exit(3);   // F12: the CKEXIT fast exit (cuda/ink_cuda.cuh:36-47), not std::exit
                }
                INK_CK(cudaMemcpy(dtab.data(), d_experts[it.new_layer], static_cast<size_t>(exp_n) * sizeof(InkExpertDev), cudaMemcpyDeviceToHost));
                const uint64_t exp_off = static_cast<uint64_t>(reinterpret_cast<intptr_t>(dst) - reinterpret_cast<intptr_t>(d_sec4));
                const InkExpertDev& live = dtab[static_cast<size_t>(it.new_expert)];
                if (live.tier != 0 || live.body_off != exp_off) {
                    std::fprintf(stderr, "[ink-d2pf] MISMATCH desc key=%d tier=%u off=%llu exp_off=%llu\n", it.new_key,
                                 static_cast<unsigned>(live.tier), static_cast<unsigned long long>(live.body_off), static_cast<unsigned long long>(exp_off));
                    std::fflush(stderr);
                    ::strata::ink::ink_fatal_exit(3);   // F12: the CKEXIT fast exit (cuda/ink_cuda.cuh:36-47), not std::exit
                }
                if (it.old_key >= 0 && it.old_key < n_keys) {
                    INK_CK(cudaMemcpy(dtab.data(), d_experts[it.old_layer], static_cast<size_t>(exp_n) * sizeof(InkExpertDev), cudaMemcpyDeviceToHost));
                    const InkExpertDev& old_live = dtab[static_cast<size_t>(it.old_expert)];
                    const InkExpertDev& old_can = e2_hexp[static_cast<size_t>(it.old_key)];
                    if (old_live.tier != old_can.tier || old_live.body_off != old_can.body_off) {
                        std::fprintf(stderr, "[ink-d2pf] MISMATCH evicted key=%d tier=%u exp_tier=%u\n", it.old_key,
                                     static_cast<unsigned>(old_live.tier), static_cast<unsigned>(old_can.tier));
                        std::fflush(stderr);
                        ::strata::ink::ink_fatal_exit(3);   // F12: the CKEXIT fast exit
                    }
                }
                ++check_ok;
            }
        }
    }
};

}  // namespace strata::ink
