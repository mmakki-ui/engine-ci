// Strata. one/core/one_store.hpp - FOLD-REST E3 (29 Nov 2026): the RAM expert store with its SSD tier and FileStore wrapper (unified from one_file_store.hpp), ONE implementation for all families.
// The body is the DeepSeek store (src/dsv41/ds4_store.hpp, sha a2b5a4fe..., lines 38-786) without a change of logic. The OS layer (Os: fd_t,
// kDirectAlign, range_reserve / range_commit / range_decommit / range_release) and the IO queue (Io: Job, push) are template parameters.
// IO-MOVE: the two are core bodies (one_os.hpp StoreOs, one_io.hpp IoQueueT); a family gives the names of its old switches only
// (ds4_store.hpp is an alias row; Inkling2 uses them when STRATA_ONE_STORE is set).
// The body reads STRATA_ONE_STORE_THP, STRATA_ONE_STORE_PREGROW and STRATA_ONE_STORE_CHUNK_SLOTS only; the old names are alias rows of the store (one-alias.txt).
// The cap rule of the store is one_store_cap_gb (core/one_place.hpp:242).
// Strata. src/dsv41/ds4_store.hpp - the RAM tier of the DeepSeek-V4.1 routed experts as a cache of its own: whole experts read
// from the model's files by unbuffered requests (the OS page cache neither used nor disturbed), kept in a fixed arena of slots
// that a replacement policy owns, filled on demand (the CPU lane's picks) and ahead of time (the lookahead's guesses).
//
// A slot holds an expert in the engine's blob layout (gate | up | down at the layer's offsets tr[r], the same as a VRAM slot), so
// the CPU lane's rows read it in place and - when the arena is registered with the GPU - the device kernels read it over PCIe
// (zero-copy, 24 GB/s on a 5070) through the same plan pointers as a VRAM expert.  An expert is three matrices at three file
// offsets (the GGUF's one tensor a role and layer): each is read aligned (4096) into the slot and moved into place (the read's
// lead of up to 4095 bytes), the blob layout leaving 8192 bytes between matrices (and around the blob) for the aligned spans.
//
// Memory: slots are allocated in chunks as they are first needed (private memory), never past the budget nor past the RAM this
// process can still get less `floor_bytes` (the owner's session and the system keep theirs).
//
// Policy (the slot to give up, among the unpinned, not GPU-visible ones): lru (oldest touch), lfu (lowest decayed hit count).
// A slot whose expert a window is computing is pinned from ensure() to release(); a slot the GPU may read is `visible` until
// sync() takes it back at a window boundary (the GPU idle), which also publishes the newly ready ones.
#pragma once

#include <algorithm>
#include <thread>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <system_error>
#include <vector>
#if defined(__linux__)
#include <sys/mman.h>   // (madvise: ds4_os.hpp gave it to the body before)
#endif

#include "one_os.hpp"          // os::open_par, os::open_direct, os::close_fd, os::StoreOs (before one_state.hpp via one_store_cap.hpp)
#include "one_io.hpp"          // IoQueueT
#include "one_store_cap.hpp"   // STRATA_ONE_STORE (the switch of the core store) and the RAM tier cap
#include "one_io_env.hpp"      // B11: STRATA_ONE_RD_ONE (STRATA_ONE_STORE_PREGROW, _CHUNK_SLOTS, _THP; an old name reaches them through its alias row)
#if defined(STRATA_ONE_MOVER_HPP) || (defined(__has_include) && __has_include("strata/core/vmm.hpp"))
#include "one_mover.hpp"       // mover::Tier2Row, mover::tier2_geo
#endif
#include "one_state.hpp"       // the STATE group "store"
#include "one_trace.hpp"       // STORE-TRACE (D19): store wait + hit/miss/byte feeds into the ONE trace LS summary

namespace strata::one {

template <class Os, class Io>
class ExpertStoreT {
public:
    struct LayerGeo {
        int n_exp = 0;
        int file[3] = {-1, -1, -1};
        uint64_t off[3] = {0, 0, 0}, stride[3] = {0, 0, 0};   // matrix r of expert e: file[r], off[r] + e stride[r]
        uint64_t bytes[3] = {0, 0, 0};
        uint64_t tr[3] = {0, 0, 0};                            // matrix r's place in the blob
        uint64_t blob = 0;                                     // the blob's bytes (gaps of 8192 between matrices)
        uint32_t s4_rows[3] = {0, 0, 0}, s4_rb[3] = {0, 0, 0};   // (lane-v27) matrix r held as S4: its rows and row bytes (0: as read)
        // Per-expert places (U10b), for a file whose experts do not lie at a fixed stride. When e_off[r] is not
        // empty, matrix r of expert e is read from e_off[r][e], e_len[r][e] bytes (off / stride / bytes of r are not used there).
        // A matrix with 0 bytes there is not read. Both empty: the fields above, as before.
        std::vector<uint64_t> e_off[3], e_len[3];
    };
    enum Policy { kLru = 0, kLfu = 1 };
    struct Stats {
        std::atomic<int64_t> hits{0}, misses{0}, prefetched{0}, prefetch_used{0}, prefetch_wasted{0}, evictions{0}, fails{0};
        std::atomic<int64_t> bytes_read{0}, wait_ns{0}, no_slot{0}, cancelled{0}, put{0};
    };
    struct Vis {                 // a slot the GPU may read from now on (dev != 0), or no longer (dev == 0)
        int layer = 0, e = 0;
        unsigned long long dev = 0;
    };

    // U-ADAPT-CORE: no value lives in this struct. A Cfg that is made reads the rows pair.store.* of the kept facts (a row that is not there reads 0). The box carries:
    // threads 8, floor_mib 8192 (8 GiB), decay 0.97, decay_every 240, reserve_slots 192 (the old defaults of this struct). A caller that sets a field wins.
    struct Cfg {
        int threads = (int) one_row("pair.store.threads");
        size_t budget_bytes = 0;           // the arena at most (grown in chunks as slots are first needed)
        size_t floor_bytes = (size_t) one_row("pair.store.floor_mib") << 20;   // RAM left alone
        Policy policy = kLru;
        float decay = (float) one_row("pair.store.decay");               // lfu: heat x decay every `decay_every` accesses of its layer
        int decay_every = (int) one_row("pair.store.decay_every");
        std::function<uint64_t()> ram_avail;   // the RAM this process can still get (~0: unknown)
        // a new chunk of the arena for the GPU to read in place: returns the device address of `host` (null: not visible)
        std::function<void*(void* host, size_t bytes)> map_chunk;
        std::function<void(void* host)> unmap_chunk;
        // lane-v39a (direct DMA on): the arena's last chunks registered with the GPU's driver as DMA sources only - no device mapping,
        // so no slot becomes a zero-copy expert - up to dma_max_bytes, once, at the start (dma_register); dma_thp: each one's 2 MB-aligned
        // interior on transparent huge pages first (madvise before it is touched and pinned: a pin keeps the pages it finds)
        std::function<bool(void* host, size_t bytes)> dma_pin;
        std::function<void(void* host)> dma_unpin;
        bool dma_thp = false;
        size_t dma_max_bytes = 0;
        size_t reserve = (size_t) one_row("pair.store.reserve_slots");   // slots kept evictable (not visible) for the window's demand and guesses
        int vis_percent = 100;             // the share of experts the GPU may take (by a fixed hash): the rest stay the CPU lane's, so both lanes work
    };

    void set_pfds(const std::vector<typename Os::fd_t>& pfds) { pfds_ = pfds; }   // (the fallback handles were reopened)
    bool init(const Cfg& c, const std::vector<LayerGeo>& layers, const std::vector<typename Os::fd_t>& dfds, const std::vector<typename Os::fd_t>& pfds) {
        cfg_ = c;
        geo_ = layers;
        dfds_ = dfds;
        pfds_ = pfds;
        size_t blob = 0;
        for (const LayerGeo& g : geo_) blob = std::max<size_t>(blob, g.blob);
        slot_bytes_ = (blob + 2 * kSlack + Os::kDirectAlign - 1) & ~(size_t) (Os::kDirectAlign - 1);
        if (blob == 0 || c.budget_bytes < slot_bytes_) return false;
        nmax_ = c.budget_bytes / slot_bytes_;
        // one reserved range for the whole arena (chunks committed as they are needed), 64 KB aligned chunks
        arena_bytes_ = ((nmax_ + kChunk - 1) / kChunk) * kChunk * slot_bytes_;
        arena_ = (uint8_t*) Os::range_reserve(arena_bytes_);
        if (arena_ == nullptr) return false;
        slots_.reset(new Slot[nmax_]);
        where_.resize(geo_.size());
        heat_.resize(geo_.size());
        hits_in_layer_.assign(geo_.size(), 0);
        for (size_t l = 0; l < geo_.size(); ++l) {
            where_[l].assign((size_t) geo_[l].n_exp, -1);
            heat_[l].assign((size_t) geo_[l].n_exp, 0.0f);
        }
        io_.reset(new Io(std::max(1, c.threads)));
        grow();   // (the first chunk now: whether the GPU can map it is known from the start)
        // STRATA_ONE_STORE_PREGROW=1 (default on Linux with the GPU mapping, =0 off): the whole arena now.  cuMemHostRegister (the GPU mapping of a chunk) taken while a kernel of
        // the decode is running waited on it for good on Linux (H100, driver 580): registering all chunks before the first
        // kernel avoids it
#if defined(__linux__)
        const bool pregrow = (cfg_.map_chunk || cfg_.dma_pin) && !(STRATA_ONE_RD_ONE("STRATA_ONE_STORE_PREGROW") != nullptr && !::strata::one::fold::flag("STRATA_ONE_STORE_PREGROW", STRATA_ONE_RD_ONE("STRATA_ONE_STORE_PREGROW")));   // (Linux: on with the GPU mapping or lane-v39a's registration)
#else
        const bool pregrow = STRATA_ONE_RD_ONE("STRATA_ONE_STORE_PREGROW") != nullptr && ::strata::one::fold::flag("STRATA_ONE_STORE_PREGROW", STRATA_ONE_RD_ONE("STRATA_ONE_STORE_PREGROW"));
#endif
        if (pregrow)
            while (grow()) {
            }
        dma_register();   // (lane-v39a: once, here - never later: a registration while a kernel runs can hang, above)
        return true;
    }
    ~ExpertStoreT() {
        io_.reset();
        for (size_t i = 0; i < chunks_.size(); ++i) {
            if (cfg_.unmap_chunk && chunk_dev_[i] != nullptr) cfg_.unmap_chunk(chunks_[i].first);
            if (cfg_.dma_unpin && i < chunk_dma_.size() && chunk_dma_[i] != 0) cfg_.dma_unpin(chunks_[i].first);   // (lane-v39a)
        }
        Os::range_release(arena_, arena_bytes_);
    }

    size_t slot_bytes() const { return slot_bytes_; }
    // lane-v9: STRATA_ONE_STORE_THP=1 - the arena's chunks in transparent huge pages (madvise), off by default
    static bool thp_on() {
        static const bool on = STRATA_ONE_RD_ONE("STRATA_ONE_STORE_THP") != nullptr && ::strata::one::fold::flag("STRATA_ONE_STORE_THP", STRATA_ONE_RD_ONE("STRATA_ONE_STORE_THP"));
        return on;
    }
    size_t slots_allocated() const { return nalloc_; }
    size_t slots_max() const { return nmax_; }
    /// (arch step 1, the Meter - its switch only) the pins on the store's slots now, of every owner: the CPU lane's holds, the cache's swaps,
    /// the S4 check's sweep (one count for all of them today; arch v2 S1 types them in step 5)
    long pins_now() {
        std::lock_guard<std::mutex> lk(mu_);
        long n = 0;
        for (size_t i = 0; i < nalloc_; ++i) n += slots_[i].pin;
        return n;
    }
    const Stats& stats() const { return st_; }
    double busy_ms() const { return io_ ? io_->busy_ms() : 0.0; }
    static constexpr size_t kSlack = 8192;

    /// trace/t1 G2 (trace mask bit 2): each expert's place in the store now - read under mu_, nothing written, no try_ready (find and begin
    /// move a slot to ready, and with it the time begin counts a hit).  out[i]: 1 ready (or its reads done and whole), 2 its reads under way,
    /// 3 not held; left as the caller set it for an expert outside the layer.
    void peek_many(int layer, const int* es, int n, uint8_t* out) {
        if (layer < 0 || layer >= (int) where_.size()) return;
        std::lock_guard<std::mutex> lk(mu_);
        for (int i = 0; i < n; ++i) {
            const int e = es[i];
            if (e < 0 || e >= (int) where_[(size_t) layer].size()) continue;
            const int s = where_[(size_t) layer][(size_t) e];
            if (s < 0) {
                out[i] = 3;
                continue;
            }
            const Slot& sp = slots_[(size_t) s];
            const int st = sp.state.load(std::memory_order_acquire);
            if (sp.layer != layer || sp.expert != e) out[i] = 3;
            else if (st == kReady) out[i] = 1;
            else if (st == kLoading)
                out[i] = sp.left.load(std::memory_order_acquire) <= 0 && !sp.bad.load(std::memory_order_acquire) ? 1 : 2;
            else out[i] = 3;
        }
    }
    /// The slot holding (layer, e) ready to read, or -1.  (Any thread; a slot found stays valid while it is pinned or visible.)
    int find(int layer, int e) const {
        if (layer < 0 || layer >= (int) where_.size()) return -1;   // (a layer the store does not cover: the DSpark drafter's)
        const int s = where_[(size_t) layer][(size_t) e];
        if (s < 0) return -1;
        Slot& sp = slots_[(size_t) s];
        try_ready(sp);
        return sp.state.load(std::memory_order_acquire) == kReady && sp.layer == layer && sp.expert == e ? s : -1;
    }
    // (lane-v27: a matrix with s4_rows is held in the S4 layout - these names say so, so no caller reads it as plain rows by accident)
    const uint8_t* slot_mat_s4(int slot, int r) const { return slots_[(size_t) slot].base + geo_[(size_t) slots_[(size_t) slot].layer].tr[r]; }
    const uint8_t* slot_blob_s4(int slot) const { return slots_[(size_t) slot].base; }
    /// The device address of the slot's blob (0: the arena is not mapped for the GPU)
    unsigned long long dev_blob(int slot) const {
        const size_t c = (size_t) slot / kChunk;
        if (c >= chunk_dev_.size() || chunk_dev_[c] == nullptr) return 0;
        return (unsigned long long) ((uint8_t*) chunk_dev_[c] + (slots_[(size_t) slot].base - (uint8_t*) chunks_[c].first));
    }

    /// Makes the experts es[0..n) of `layer` ready and pinned (reading what is not here), waiting for the reads; the
    /// caller releases them.  False if a read failed or no slot could be had for one (ok[i] says which are fine; the caller
    /// reads the others another way).
    bool ensure(int layer, const int* es, int n, std::vector<char>& ok) {
        std::vector<int> sl;
        begin(layer, es, n, ok, sl);
        return wait_slots(sl, ok, 0, n);
    }
    /// The first half of ensure(): the experts' slots found or their reads started (pinned), no waiting.  sl[i] is the slot or -1.
    void begin(int layer, const int* es, int n, std::vector<char>& ok, std::vector<int>& sl) {
        ok.assign((size_t) n, 0);
        sl.assign((size_t) n, -1);
        if (layer < 0 || layer >= (int) geo_.size()) return;
        long long ot_hits = 0, ot_misses = 0, ot_bytes = 0;
        {
            std::unique_lock<std::mutex> lk(mu_);
            for (int i = 0; i < n; ++i) {
                const int e = es[i];
                touch_heat(layer, e);
                int s = where_[(size_t) layer][(size_t) e];
                // SW1 (U10b MINOR 1): a guess that cancel_stale() dropped, wanted now: its reads end soon (dropped unread, or done); then the slot is free
                // (bad) and the demand starts its own reads, or it is ready (the read had begun) and the demand takes it as it is.
                // The wait does NOT hold mu_ (before: every other caller of the store blocked behind one running read): the lock is given up at each
                // yield and the slot is read again after it (another thread may have finished or reused it in between).
                while (s >= 0 && slots_[(size_t) s].cancel.load(std::memory_order_acquire) && slots_[(size_t) s].state.load() == kLoading) {
                    Slot& cs = slots_[(size_t) s];
                    if (cs.left.load(std::memory_order_acquire) > 0) {
                        lk.unlock();
                        std::this_thread::yield();
                        lk.lock();
                        s = where_[(size_t) layer][(size_t) e];
                        continue;
                    }
                    finish(cs);
                    s = where_[(size_t) layer][(size_t) e];
                }
                if (s >= 0) {
                    Slot& sp = slots_[(size_t) s];
                    try_ready(sp);
                    if (sp.state.load() == kReady && !sp.prefetch) {
                        st_.hits.fetch_add(1, std::memory_order_relaxed);
                        ++ot_hits;
                    }
                    if (sp.prefetch) st_.prefetch_used.fetch_add(1, std::memory_order_relaxed);
                    sp.prefetch = false;
                    sp.pin++;
                    sp.tick = ++clock_;
                    sl[(size_t) i] = s;
                    continue;
                }
                st_.misses.fetch_add(1, std::memory_order_relaxed);
                ++ot_misses;
                long long miss_b = 0;
                s = start_fill(layer, e, true, &miss_b);
                if (s >= 0) ot_bytes += miss_b;
                sl[(size_t) i] = s;
            }
        }
        if (strata_ot_on() && (ot_hits > 0 || ot_misses > 0 || ot_bytes > 0))
            strata_ot_store_add(0LL, ot_bytes, ot_hits, ot_misses);
    }
    /// True when the reads of slot sl (from begin) are all done.
    bool loaded(int s) const { return s >= 0 && slots_[(size_t) s].left.load(std::memory_order_acquire) <= 0; }
    /// The second half: waits for the slots sl[a..b) and marks ok[i] for the good ones.  False if any failed or had no slot.
    bool wait_slots(std::vector<int>& sl, std::vector<char>& ok, int a, int b) {
        const auto t0 = std::chrono::steady_clock::now();
        bool all = true;
        for (int i = a; i < b; ++i) {
            const int s = sl[(size_t) i];
            if (s < 0) {
                all = false;
                continue;
            }
            Slot& sp = slots_[(size_t) s];
            while (sp.left.load(std::memory_order_acquire) > 0) io_->wait_any(2000);
            std::lock_guard<std::mutex> lk(mu_);
            finish(sp);
            if (sp.state.load() == kReady) ok[(size_t) i] = 1;
            else {
                sp.pin--;
                // a failed read frees the slot, but a second holder keeps its pin until its own wait: take_slot does not give the slot away before
                // (review U5A-NEON U5A-S1); with the last pin back, the slot is below the hint of take_slot perhaps
                if (sp.pin == 0 && sp.state.load() == kFree) free_hint_ = std::min<size_t>(free_hint_, (size_t) s);
                sl[(size_t) i] = -1;
                all = false;
            }
        }
        const long long wait_ns = (long long) std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count();
        st_.wait_ns.fetch_add((int64_t) wait_ns, std::memory_order_relaxed);
        if (strata_ot_on() && a < b) strata_ot_store_add(wait_ns, 0LL, 0LL, 0LL);
        return all;
    }
    void release(int layer, const int* es, int n, const std::vector<char>& ok) {
        if (layer < 0 || layer >= (int) geo_.size()) return;
        std::lock_guard<std::mutex> lk(mu_);
        for (int i = 0; i < n; ++i)
            if (ok[(size_t) i]) {
                const int s = where_[(size_t) layer][(size_t) es[i]];
                if (s >= 0 && slots_[(size_t) s].pin > 0) slots_[(size_t) s].pin--;
            }
    }
    /// lane-v39b: (layer, e)'s slot pinned if it is ready this moment, else -1 - no heat, tick, hit or prefetch counts (a prompt's
    /// CPU lane must not move the decode cache's policy); the caller gives it back with unpin_quiet.  (Any thread.)
    int pin_quiet(int layer, int e) {
        if (layer < 0 || layer >= (int) where_.size() || e < 0 || e >= (int) where_[(size_t) layer].size()) return -1;
        std::lock_guard<std::mutex> lk(mu_);
        const int s = where_[(size_t) layer][(size_t) e];
        if (s < 0) return -1;
        Slot& sp = slots_[(size_t) s];
        try_ready(sp);
        if (sp.state.load(std::memory_order_acquire) != kReady || sp.layer != layer || sp.expert != e) return -1;
        sp.pin++;
        return s;
    }
    void unpin_quiet(int s) {
        if (s < 0 || (size_t) s >= nalloc_) return;
        std::lock_guard<std::mutex> lk(mu_);
        if (slots_[(size_t) s].pin > 0) slots_[(size_t) s].pin--;
    }
    /// Starts reading (layer, e) if it is neither here nor on its way (a guess: unpinned, may be given up before it is used).
    void prefetch(int layer, int e) {
        if (layer < 0 || layer >= (int) geo_.size() || e < 0 || e >= geo_[(size_t) layer].n_exp) return;
        if (where_[(size_t) layer][(size_t) e] >= 0) return;
        long long pf_bytes = 0;
        bool queued = false;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (where_[(size_t) layer][(size_t) e] >= 0) return;
            if (start_fill(layer, e, false, &pf_bytes) >= 0) {
                st_.prefetched.fetch_add(1, std::memory_order_relaxed);
                queued = true;
            }
        }
        if (queued && strata_ot_on() && pf_bytes > 0) strata_ot_store_add(0LL, pf_bytes, 0LL, 0LL);
    }
    /// Reads the experts of `list` (layer, expert; hottest first) into free slots and returns when they are in (a start that
    /// is already warm: the profile's hottest, so the first tokens find them).  The first `list.size()` fit the arena less
    /// `leave` slots; returns how many were read.
    size_t preload(const std::vector<std::pair<int, int>>& list, size_t leave) {
        size_t n = 0;
        {
            std::lock_guard<std::mutex> lk(mu_);
            const size_t room = nmax_ > leave ? nmax_ - leave : 0;
            const size_t want = std::min(list.size(), room);
            // PREFAULT-ds Fault 2: pre-grow up to want + leave before choosing take so a RAM-floor stop drops the coldest tail, never the hottest head.
            const size_t target_alloc = std::min(nmax_, want + leave);
            while (nalloc_ < target_alloc && grow()) {}
            const size_t avail_room = nalloc_ > leave ? nalloc_ - leave : 0;
            const size_t take = std::min(want, avail_room);
            for (size_t k = take; k-- > 0;) {   // (coldest first: the hottest land in top DMA slots with the newest ticks)
                const int layer = list[k].first, e = list[k].second;
                if (layer < 0 || layer >= (int) geo_.size() || e < 0 || e >= geo_[(size_t) layer].n_exp) continue;
                if (where_[(size_t) layer][(size_t) e] >= 0) continue;
                const int s = start_fill(layer, e, false);
                if (s < 0) break;
                slots_[(size_t) s].prefetch = false;   // (warm, not a guess)
                ++n;
            }
        }
        for (size_t i = 0;; ++i) {   // until every read is done
            bool busy = false;
            {
                std::lock_guard<std::mutex> lk(mu_);
                for (size_t j = 0; j < nalloc_; ++j) {
                    Slot& sp = slots_[j];
                    if (sp.state.load(std::memory_order_acquire) != kLoading) continue;
                    if (sp.left.load(std::memory_order_acquire) > 0) busy = true;
                    else {
                        try_ready(sp);
                        if (sp.state.load(std::memory_order_acquire) == kLoading) finish(sp);
                    }
                }
            }
            if (!busy) break;
            io_->wait_any(5000);
        }
        return n;
    }
    /// A slot for (layer, e) that the caller fills with the expert's blob itself (an expert the VRAM cache gives back to the CPU lane: its bytes
    /// are in memory already, so no read from the SSD while the lane waits).  Returns the blob's address, or nullptr (it is here already, or
    /// no slot can be had).  The slot is pinned and not findable until put_done().
    uint8_t* put_begin(int layer, int e) {
        if (layer < 0 || layer >= (int) geo_.size() || e < 0 || e >= geo_[(size_t) layer].n_exp) return nullptr;
        std::lock_guard<std::mutex> lk(mu_);
        if (where_[(size_t) layer][(size_t) e] >= 0) return nullptr;
        const int s = take_slot(false);
        if (s < 0) return nullptr;
        Slot& sp = slots_[(size_t) s];
        if (sp.layer >= 0 && sp.expert >= 0) {
            where_[(size_t) sp.layer][(size_t) sp.expert] = -1;
            if (sp.prefetch) st_.prefetch_wasted.fetch_add(1, std::memory_order_relaxed);
            st_.evictions.fetch_add(1, std::memory_order_relaxed);
        }
        sp.layer = layer;
        sp.expert = e;
        sp.pin = 1;
        sp.prefetch = false;
        sp.visible = false;
        sp.tick = ++clock_;
        sp.bad.store(false);
        sp.cancel.store(false);
        sum_reset(sp, layer, e);   // (lane-v32)
        sp.left.store(1, std::memory_order_release);
        sp.state.store(kLoading, std::memory_order_release);
        where_[(size_t) layer][(size_t) e] = s;
        st_.put.fetch_add(1, std::memory_order_relaxed);
        return sp.base;
    }
    void put_done(int layer, int e, bool ok) {
        std::lock_guard<std::mutex> lk(mu_);
        const int s = where_[(size_t) layer][(size_t) e];
        if (s < 0) return;
        Slot& sp = slots_[(size_t) s];
        if (sp.pin > 0) sp.pin--;
        if (ok) {
            sp.left.store(0, std::memory_order_release);
            sp.state.store(kReady, std::memory_order_release);
        } else {
            where_[(size_t) layer][(size_t) e] = -1;
            sp.layer = sp.expert = -1;
            sp.left.store(0, std::memory_order_release);
            sp.state.store(kFree, std::memory_order_release);
            free_hint_ = std::min<size_t>(free_hint_, (size_t) s);
        }
    }
    /// (lever 1, the prep overlap switch) a guess was ever started: prefetch()'s count, which nothing resets.  Until then no slot is a guess -
    /// start_fill marks one only for prefetch() (counted there) and preload() (which clears the mark under the same lock) - so
    /// cancel_stale() would mark nothing and its walk over every slot can be left out (models/prep_overlap_model.py, part S)
    bool any_guess() const { return st_.prefetched.load(std::memory_order_relaxed) > 0; }
    /// Guesses still waiting in the queue for a layer the token is past: dropped unread (their slots free once the queue has gone by)
    void cancel_stale(int layer_now) {
        std::lock_guard<std::mutex> lk(mu_);
        for (size_t i = 0; i < nalloc_; ++i) {
            Slot& sp = slots_[i];
            if (sp.prefetch && sp.pin == 0 && sp.layer >= 0 && sp.layer <= layer_now && sp.state.load(std::memory_order_acquire) == kLoading)
                sp.cancel.store(true, std::memory_order_release);
        }
    }
    /// An access the host saw for an expert the GPU computed (keeps it warm in the policy's eyes).
    void touch(int layer, int e) {
        if (layer < 0 || layer >= (int) where_.size()) return;
        std::lock_guard<std::mutex> lk(mu_);
        touch_heat(layer, e);
        const int s = where_[(size_t) layer][(size_t) e];
        if (s >= 0) slots_[(size_t) s].tick = ++clock_;
    }
    bool gpu_mapped() const { return !chunk_dev_.empty() && chunk_dev_[0] != nullptr; }
    /// The arena's address range (the device sees its host pointers as they are when the mapping is the identity)
    unsigned long long arena_lo() const { return (unsigned long long) (uintptr_t) arena_; }
    unsigned long long arena_hi() const { return (unsigned long long) (uintptr_t) (arena_ + arena_bytes_); }
    bool identity_mapped() const {
        for (size_t i = 0; i < chunks_.size(); ++i)
            if (chunk_dev_[i] != nullptr && chunk_dev_[i] != chunks_[i].first) return false;
        return true;
    }
    size_t max_blob() const { return slot_bytes_ - 2 * kSlack; }

    // ---- lane-v39a (direct DMA on): a prompt's store expert DMA'd straight from its slot
    /// (layer, e)'s slot pinned if it is ready there now, else -1 - no heat, tick or hit counted (a prompt's DMA source must not move the
    /// decode cache's policy); unpin() gives it back.  A pinned slot is neither given up (take_slot) nor shrunk away (shrink_chunks).
    int pin_ready(int layer, int e) {
        if (layer < 0 || layer >= (int) where_.size() || e < 0 || e >= geo_[(size_t) layer].n_exp) return -1;
        std::lock_guard<std::mutex> lk(mu_);
        const int s = where_[(size_t) layer][(size_t) e];
        if (s < 0) return -1;
        Slot& sp = slots_[(size_t) s];
        try_ready(sp);
        if (sp.state.load(std::memory_order_acquire) != kReady || sp.layer != layer || sp.expert != e) return -1;
        sp.pin++;
        return s;
    }
    void unpin(int s) {
        std::lock_guard<std::mutex> lk(mu_);
        if (s >= 0 && (size_t) s < nalloc_ && slots_[(size_t) s].pin > 0) slots_[(size_t) s].pin--;
    }
    /// The slot lies in a chunk registered for DMA (any thread: the registered chunks are [dma_lo_, dma_hi_) - set once at the start,
    /// dma_hi_ lowered by shrink_chunks when it gives one back)
    bool slot_dma(int s) const {
        if (s < 0) return false;
        const size_t c = (size_t) s / kChunk;
        return c >= dma_lo_ && c < dma_hi_.load(std::memory_order_acquire);
    }
    size_t dma_slots() const {
        const size_t hi = std::min(dma_hi_.load(std::memory_order_acquire) * kChunk, nalloc_), lo = dma_lo_ * kChunk;
        return hi > lo ? hi - lo : 0;
    }
    size_t dma_bytes() const { return dma_slots() * slot_bytes_; }

    // ---- lane-v32 (rows27 on; the store checksums can be switched off): a checksum word a matrix a slot, of the matrix's bytes in the file's layout mixed
    // with (layer, expert, matrix) - so a copy out of the store can tell that it copied that expert's matrix and nothing else.  Written by
    // the store's reads (start_fill -> the io thread) and by sum_set (an expert the VRAM cache gives back); 0 while a slot is filled.
    void set_sums(bool on) { sums_on_.store(on, std::memory_order_release); }   // (before the first read: at the store's start)
    bool sums() const { return sums_on_.load(std::memory_order_acquire); }
    static uint64_t sum_key(int layer, int e, int r) {
        uint64_t k = ((uint64_t) (uint32_t) layer << 40) ^ ((uint64_t) (uint32_t) e << 8) ^ (uint64_t) (uint32_t) r;
        k = (k + 0x9E3779B97F4A7C15ull) * 0xBF58476D1CE4E5B9ull;
        return k ^ (k >> 31);
    }
    /// The slot a pointer into the arena lies in, or -1 (any thread; the slots are slot_bytes_ apart from the arena's start)
    int slot_of(const void* p) const {
        const uint8_t* q = (const uint8_t*) p;
        if (arena_ == nullptr || slot_bytes_ == 0 || q < arena_ || q >= arena_ + arena_bytes_) return -1;
        const size_t i = (size_t) (q - arena_) / slot_bytes_;
        return i < nalloc_ ? (int) i : -1;
    }
    /// h: io_sum64 of matrix r of (layer, e) in the file's layout, as the caller put it into the slot at `blob` (between put_begin and put_done)
    void sum_set(const void* blob, int layer, int e, int r, uint64_t h) {
        const int s = slot_of(blob);
        if (s >= 0 && r >= 0 && r < 3) slots_[(size_t) s].sum[r].store(h ^ sum_key(layer, e, r), std::memory_order_release);
    }
    /// h: io_sum64 of what the caller copied out of `slot` as matrix r of (layer, e) - true when it is that matrix
    bool sum_ok(int slot, int layer, int e, int r, uint64_t h) const {
        return slot >= 0 && (size_t) slot < nalloc_ && r >= 0 && r < 3 &&
               (h ^ sum_key(layer, e, r)) == slots_[(size_t) slot].sum[r].load(std::memory_order_acquire);
    }
    /// An io job that copies matrix r of (layer, e) out of the store (j.mem: the matrix in its slot): the checksum it must meet
    void sum_job(typename Io::Job& j, int layer, int e, int r) const {
        const int s = slot_of(j.mem);
        if (s < 0 || r < 0 || r >= 3) return;
        Slot& sp = slots_[(size_t) s];
        j.sum = &sp.sum[r];
        j.sum_ident = &sp.ident;
        j.sum_key = sum_key(layer, e, r);
        j.sum_layer = layer;
        j.sum_e = e;
        j.sum_r = r;
    }
    /// What `slot` holds now (for the log; -1, -1: nothing yet)
    void slot_now(int slot, int& layer, int& e) const {
        layer = e = -1;
        if (slot < 0 || (size_t) slot >= nalloc_) return;
        const uint64_t id = slots_[(size_t) slot].ident.load(std::memory_order_acquire);
        layer = (int) (id >> 32);
        e = (int) (uint32_t) id;
    }

    /// At a window boundary (nothing reading the slots; the caller applies `ev` to the device's table before the next window):
    /// every ready slot not visible yet becomes visible (`gpu_ok(layer, e)`: false for an expert VRAM holds), and visible
    /// slots of the lowest score are taken back until `cfg.reserve` slots can be given up.  Returns the number of events.
    size_t sync(std::vector<Vis>& ev, const std::function<bool(int, int)>& gpu_ok) {
        std::lock_guard<std::mutex> lk(mu_);
        size_t nvis = 0, nfree = 0;
        for (size_t i = 0; i < nalloc_; ++i) {
            Slot& sp = slots_[i];
            if (sp.state.load(std::memory_order_acquire) == kLoading && sp.left.load(std::memory_order_acquire) == 0) {
                try_ready(sp);
                if (sp.state.load(std::memory_order_acquire) == kLoading) finish(sp);
            }
            const int st = sp.state.load(std::memory_order_acquire);
            if (st == kFree) {
                ++nfree;
                continue;
            }
            if (st != kReady) continue;
            if (sp.visible) {
                ++nvis;
                continue;
            }
            if (sp.pin == 0) ++nfree;
            if (sp.pin == 0 && dev_blob((int) i) != 0 && gpu_ok(sp.layer, sp.expert) && !sp.prefetch && vis_hash(sp.layer, sp.expert) < cfg_.vis_percent) {
                sp.visible = true;
                ++nvis;
                if (sp.pin == 0) --nfree;
                ev.push_back({sp.layer, sp.expert, dev_blob((int) i)});
            }
        }
        // give slots back until the reserve is there: the visible ones with the lowest score
        if (nfree < cfg_.reserve && nvis > 0) {
            std::vector<std::pair<double, size_t>> cand;
            cand.reserve(nvis);
            for (size_t i = 0; i < nalloc_; ++i)
                if (slots_[i].visible && slots_[i].state.load(std::memory_order_acquire) == kReady) cand.push_back({score(slots_[i]), i});
            const size_t want = std::min(cand.size(), cfg_.reserve - nfree);
            std::partial_sort(cand.begin(), cand.begin() + (long) want, cand.end());
            for (size_t k = 0; k < want; ++k) {
                Slot& sp = slots_[cand[k].second];
                sp.visible = false;
                ev.push_back({sp.layer, sp.expert, 0ull});
            }
        }
        return ev.size();
    }
    /// RAM is short: gives back whole chunks from the end of the arena (their experts forgotten) - up to `want`, stopping at one
    /// with a slot in use (pinned, loading, or GPU-visible).  Returns the chunks given back.
    size_t shrink_chunks(size_t want) {
        std::lock_guard<std::mutex> lk(mu_);
        size_t done = 0;
        while (done < want && !chunks_.empty()) {
            const size_t c = chunks_.size() - 1, first = c * kChunk;
            bool busy = false;
            for (size_t i = first; i < nalloc_ && !busy; ++i) {
                Slot& sp = slots_[i];
                if (sp.state.load(std::memory_order_acquire) == kLoading && sp.left.load(std::memory_order_acquire) == 0) {   // (read by now)
                    try_ready(sp);
                    if (sp.state.load(std::memory_order_acquire) == kLoading) finish(sp);
                }
                busy = sp.pin > 0 || sp.visible || sp.state.load(std::memory_order_acquire) == kLoading;
            }
            if (busy) break;
            for (size_t i = first; i < nalloc_; ++i) {
                Slot& sp = slots_[i];
                if (sp.layer >= 0 && sp.expert >= 0) {
                    where_[(size_t) sp.layer][(size_t) sp.expert] = -1;
                    st_.evictions.fetch_add(1, std::memory_order_relaxed);
                }
                sp.layer = sp.expert = -1;
                sp.prefetch = false;
                sp.state.store(kFree, std::memory_order_release);
                sp.base = nullptr;
            }
            if (cfg_.unmap_chunk && chunk_dev_[c] != nullptr) cfg_.unmap_chunk(chunks_[c].first);
            if (c < chunk_dma_.size() && chunk_dma_[c] != 0) {   // (lane-v39a: no slot of it is pinned - checked above - so no DMA reads it)
                dma_hi_.store(std::min(dma_hi_.load(std::memory_order_acquire), c), std::memory_order_release);
                if (cfg_.dma_unpin) cfg_.dma_unpin(chunks_[c].first);
            }
            Os::range_decommit(chunks_[c].first, chunks_[c].second);
            chunks_.pop_back();
            chunk_dev_.pop_back();
            if (c < chunk_dma_.size()) chunk_dma_.pop_back();
            nalloc_ = first;
            free_hint_ = std::min(free_hint_, first);
            ++done;
            ++shrunk_;
        }
        return done;
    }
    size_t shrunk() const { return shrunk_; }
    /// An expert VRAM took over: no longer a visible slot
    void unmark(int layer, int e) {
        if (layer < 0 || layer >= (int) where_.size()) return;
        std::lock_guard<std::mutex> lk(mu_);
        const int s = where_[(size_t) layer][(size_t) e];
        if (s >= 0) slots_[(size_t) s].visible = false;
    }
    size_t visible_count() const {
        std::lock_guard<std::mutex> lk(mu_);   // (review STAGE1-NEON B-F5: nalloc_ and visible are written under mu_)
        size_t n = 0;
        for (size_t i = 0; i < nalloc_; ++i) n += slots_[i].visible ? 1 : 0;
        return n;
    }
    /// The slots that a read can take now: the ones that take_slot gives up (free, ready with no pin and not visible, or a read that is done).
    /// A slot with a pin, a visible slot and a slot whose reads run are not counted. Counted to `cap` (0: all); the scan stops there.
    /// One locked pass: the core step reads it for each wave (reviews STAGE1-NEON B-F5, CORE-U4 open item 3).
    size_t free_slots(size_t cap = 0) const {
        std::lock_guard<std::mutex> lk(mu_);
        size_t n = 0;
        for (size_t i = 0; i < nalloc_ && (cap == 0 || n < cap); ++i) {
            const Slot& sp = slots_[i];
            if (sp.pin > 0 || sp.visible) continue;
            const int st = sp.state.load(std::memory_order_acquire);
            if (st == kFree || st == kReady || (st == kLoading && sp.left.load(std::memory_order_acquire) == 0)) ++n;
        }
        return n;
    }

private:
    static constexpr int kFree = 0, kLoading = 1, kReady = 2, kFailed = 3;
    // slots a chunk of the arena (the unit the GPU mapping registers; STRATA_ONE_STORE_CHUNK_SLOTS: a test knob for the registration segment size)
    static size_t chunk_slots() {
        const char* e = STRATA_ONE_RD_ONE("STRATA_ONE_STORE_CHUNK_SLOTS");
        const long v = e ? ::strata::one::fold::inum("STRATA_ONE_STORE_CHUNK_SLOTS", e, -2147483647L, 2147483647L) : 0;
        return v >= 8 && v <= 4096 ? (size_t) v : 64;
    }
    const size_t kChunk = chunk_slots();
    struct Slot {
        uint8_t* base = nullptr;   // the blob's first byte
        int layer = -1, expert = -1, pin = 0;
        bool prefetch = false, visible = false;
        std::atomic<int> state{kFree}, left{0};
        std::atomic<bool> bad{false}, cancel{false};
        uint64_t tick = 0;
        std::atomic<uint64_t> sum[3] = {};        // (lane-v32) matrix r's checksum, 0: none (being filled, or the store checksums off)
        std::atomic<uint64_t> ident{~0ull};       // (lane-v32) layer << 32 | expert of what the slot was last given to
    };
    std::atomic<bool> sums_on_{false};            // (lane-v32: set_sums)
    void sum_reset(Slot& sp, int layer, int e) {  // (lane-v32) a slot given to (layer, e): mu_ held, before its reads / its put
        if (!sums_on_.load(std::memory_order_acquire)) return;
        for (std::atomic<uint64_t>& x : sp.sum) x.store(0, std::memory_order_release);
        sp.ident.store(((uint64_t) (uint32_t) layer << 32) | (uint64_t) (uint32_t) e, std::memory_order_release);
    }

    static int vis_hash(int layer, int e) { return (int) (((unsigned) layer * 2654435761u + (unsigned) e * 40503u) >> 7) % 100; }
    double score(const Slot& sp) const {
        if (cfg_.policy == kLru) return (double) sp.tick;
        return (double) heat_[(size_t) sp.layer][(size_t) sp.expert] + 1e-9 * (double) sp.tick;
    }
    void touch_heat(int layer, int e) {
        heat_[(size_t) layer][(size_t) e] += 1.0f;
        if (cfg_.policy != kLru && ++hits_in_layer_[(size_t) layer] % (uint64_t) std::max(1, cfg_.decay_every) == 0)
            for (float& h : heat_[(size_t) layer]) h *= cfg_.decay;   // (a linear pass over 384 floats every 240 accesses of that layer)
    }
    // a slot for (layer, e) and its reads started; -1 if there is none to be had.  mu_ held.
    int start_fill(int layer, int e, bool demand, long long* bytes_out = nullptr) {
        int s = take_slot(demand);
        if (s < 0) {
            st_.no_slot.fetch_add(1, std::memory_order_relaxed);
            return -1;
        }
        Slot& sp = slots_[(size_t) s];
        if (sp.layer >= 0 && sp.expert >= 0) {
            where_[(size_t) sp.layer][(size_t) sp.expert] = -1;
            if (sp.prefetch) st_.prefetch_wasted.fetch_add(1, std::memory_order_relaxed);
            st_.evictions.fetch_add(1, std::memory_order_relaxed);
        }
        sp.layer = layer;
        sp.expert = e;
        sp.pin = demand ? 1 : 0;
        sp.prefetch = !demand;
        sp.visible = false;
        sp.tick = ++clock_;
        sp.state.store(kLoading, std::memory_order_release);
        sp.bad.store(false);
        sp.cancel.store(false);
        sum_reset(sp, layer, e);   // (lane-v32)
        const LayerGeo& g = geo_[(size_t) layer];
        int nj = 0;   // (the matrices with bytes; 3 when no per-expert place is set)
        for (int r = 0; r < 3; ++r) nj += (g.e_off[r].empty() || g.e_len[r][(size_t) e] != 0) ? 1 : 0;
        sp.left.store(nj, std::memory_order_release);
        where_[(size_t) layer][(size_t) e] = s;
        typename Io::Job jobs[3];
        int k = 0;
        uint64_t total = 0;
        for (int r = 0; r < 3; ++r) {
            const bool per = !g.e_off[r].empty();   // (U10b: this matrix has a place for each expert)
            const uint64_t off = per ? g.e_off[r][(size_t) e] : g.off[r] + (uint64_t) e * g.stride[r];
            const uint64_t len = per ? g.e_len[r][(size_t) e] : g.bytes[r];
            if (per && len == 0) continue;
            total += len;
            const uint64_t lead = off % Os::kDirectAlign;
            uint8_t* fin = sp.base + g.tr[r];   // where the matrix belongs
            // the aligned read lands the file's byte `off` at dst + lead: dst is fin - lead rounded down to 4096 (its span spills
            // under 4096 bytes either way into the blob's gaps), the matrix is then moved up to fin
            uint8_t* dst = (uint8_t*) ((uintptr_t) (fin - lead) & ~(uintptr_t) (Os::kDirectAlign - 1));
            typename Io::Job& j = jobs[k++];
            j.fd = pfds_[(size_t) g.file[r]];
            j.dfd = dfds_[(size_t) g.file[r]];
            j.off = off;
            j.len = len;
            j.dst = dst;
            j.keep = fin;
            j.left = &sp.left;
            j.bad = &sp.bad;
            j.cancel = demand ? nullptr : &sp.cancel;
            j.s4_rows = g.s4_rows[r];   // (lane-v27: packed into S4 once in place, before the slot can be found ready)
            j.s4_rb = g.s4_rb[r];
            j.s4_dir = g.s4_rows[r] > 0 ? 1 : 0;
            if (sums_on_.load(std::memory_order_acquire)) {   // (lane-v32 W1: the io thread writes the matrix's checksum before `left` counts down)
                j.sum = &sp.sum[r];
                j.sum_key = sum_key(layer, e, r);
            }
        }
        st_.bytes_read.fetch_add((int64_t) total, std::memory_order_relaxed);
        if (bytes_out != nullptr) *bytes_out = (long long) total;
#if defined(__linux__)
        if (thp_on()) {   // (lane-v10b: STRATA_ONE_STORE_THP=1 - huge pages for the blob's 2 MB-aligned interior only, before the reads fault it in)
            const uintptr_t h2 = (uintptr_t) 2 << 20;
            const uintptr_t lo = ((uintptr_t) sp.base + h2 - 1) & ~(h2 - 1), hi = ((uintptr_t) sp.base + g.blob) & ~(h2 - 1);
            if (hi > lo) ::madvise((void*) lo, hi - lo, MADV_HUGEPAGE);
        }
#endif
        io_->push(jobs, nj, !demand);   // (a guess waits behind every demand read)
        return s;
    }
    // loading -> ready once its reads are done and whole (lock-free; a failed one is cleaned up by finish / take_slot)
    void try_ready(Slot& sp) const {
        int want = kLoading;
        if (sp.left.load(std::memory_order_acquire) == 0 && !sp.bad.load(std::memory_order_acquire))
            sp.state.compare_exchange_strong(want, kReady, std::memory_order_acq_rel);
    }
    void finish(Slot& sp) {   // mu_ held; reads done
        if (sp.state.load() != kLoading) return;
        if (sp.bad.load()) {
            where_[(size_t) sp.layer][(size_t) sp.expert] = -1;
            sp.layer = sp.expert = -1;
            sp.state.store(kFree, std::memory_order_release);
            free_hint_ = std::min<size_t>(free_hint_, (size_t) (&sp - slots_.get()));   // (the free slot is below the hint: take_slot must find it)
            sp.prefetch = false;
            if (sp.cancel.load()) st_.cancelled.fetch_add(1, std::memory_order_relaxed);
            else st_.fails.fetch_add(1, std::memory_order_relaxed);
            return;
        }
        sp.state.store(kReady, std::memory_order_release);
    }
    bool grow() {
        if (nalloc_ >= nmax_) return false;
        const size_t n = std::min(kChunk, nmax_ - nalloc_);
        const size_t bytes = n * slot_bytes_;
        const uint64_t avail = cfg_.ram_avail ? cfg_.ram_avail() : ~uint64_t{0};
        if (avail != ~uint64_t{0} && avail < bytes + cfg_.floor_bytes) return false;
        void* p = arena_ + nalloc_ * slot_bytes_;
        if (!Os::range_commit(p, bytes)) return false;
        chunk_dma_.push_back(0);   // (lane-v39a: registered only by dma_register, at the start)
        chunks_.push_back({p, bytes});
        void* dev = cfg_.map_chunk ? cfg_.map_chunk(p, bytes) : nullptr;
        chunk_dev_.push_back(dev);
        for (size_t i = 0; i < n; ++i) slots_[nalloc_ + i].base = (uint8_t*) p + i * slot_bytes_ + kSlack;
        nalloc_ += n;
        return true;
    }
    // the slot to give up (or a free one): the policy's lowest among the unpinned, not visible, ready ones.  mu_ held.
    int take_slot(bool demand) {
        for (size_t i = free_hint_; i < nalloc_; ++i)
            if (slots_[i].state.load(std::memory_order_acquire) == kFree && slots_[i].pin == 0) {   // (a failed read frees a slot that a second holder still pins: U5A-S1)
                free_hint_ = i + 1;
                return (int) i;
            }
        if (grow()) return take_slot(demand);
        int best = -1;
        double bv = 0;
        for (size_t i = 0; i < nalloc_; ++i) {
            Slot& sp = slots_[i];
            if (sp.state.load(std::memory_order_acquire) == kLoading && sp.left.load(std::memory_order_acquire) == 0) {
                try_ready(sp);
                if (sp.state.load(std::memory_order_acquire) == kLoading) finish(sp);
                if (sp.state.load(std::memory_order_acquire) == kFree && sp.pin == 0) {
                    free_hint_ = std::min(free_hint_, i);
                    return (int) i;
                }
            }
            if (sp.pin > 0 || sp.visible || sp.state.load(std::memory_order_acquire) != kReady) continue;
            const double v = score(sp);
            if (best < 0 || v < bv) {
                best = (int) i;
                bv = v;
            }
        }
        if (best < 0) return -1;
        free_hint_ = std::min<size_t>(free_hint_, (size_t) best);
        return best;
    }

    Cfg cfg_;
    std::vector<LayerGeo> geo_;
    std::vector<typename Os::fd_t> dfds_, pfds_;
    size_t slot_bytes_ = 0, nmax_ = 0, nalloc_ = 0, free_hint_ = 0, arena_bytes_ = 0;
    uint8_t* arena_ = nullptr;
    size_t shrunk_ = 0;
    std::unique_ptr<Slot[]> slots_;
    std::vector<std::pair<void*, size_t>> chunks_;
    std::vector<void*> chunk_dev_;
    // lane-v39a: the arena's LAST chunks registered for DMA, from the top down, while they fit cfg_.dma_max_bytes and the RAM this process
    // can still get stays above the floor - the preload reads the coldest first into the lowest free slot, so the top slots hold the
    // hottest experts; each chunk's interior madvised (dma_thp), touched, then pinned; the first refusal ends it.  Once, in init().
    void dma_register() {
        dma_lo_ = chunks_.size();
        if (!cfg_.dma_pin || chunks_.empty() || cfg_.dma_max_bytes == 0) {
            dma_hi_.store(dma_lo_, std::memory_order_release);
            return;
        }
        size_t c = chunks_.size(), done = 0;
        while (c > 0) {
            void* p = chunks_[c - 1].first;
            const size_t b = chunks_[c - 1].second;
            if (done + b > cfg_.dma_max_bytes) break;
            const uint64_t avail = cfg_.ram_avail ? cfg_.ram_avail() : ~uint64_t{0};
            if (avail != ~uint64_t{0} && avail < b + cfg_.floor_bytes) break;
#if defined(__linux__)
            if (cfg_.dma_thp) {
                const uintptr_t h2 = (uintptr_t) 2 << 20;
                const uintptr_t lo = ((uintptr_t) p + h2 - 1) & ~(h2 - 1), hi = ((uintptr_t) p + b) & ~(h2 - 1);
                if (hi > lo) ::madvise((void*) lo, hi - lo, MADV_HUGEPAGE);
            }
#endif
            for (size_t o = 0; o < b; o += 4096) ((volatile uint8_t*) p)[o] = 0;
            if (!cfg_.dma_pin(p, b)) break;
            chunk_dma_[c - 1] = 1;
            done += b;
            --c;
        }
        dma_lo_ = c;
        dma_hi_.store(done > 0 ? chunks_.size() : c, std::memory_order_release);
    }
    std::vector<char> chunk_dma_;                 // (lane-v39a) chunk -> registered for DMA (1); mu_ or the start
    size_t dma_lo_ = 0;                           // (lane-v39a) the registered chunks [dma_lo_, dma_hi_)
    std::atomic<size_t> dma_hi_{0};
    std::vector<std::vector<int>> where_;
    std::vector<std::vector<float>> heat_;
    std::vector<uint64_t> hits_in_layer_;
    uint64_t clock_ = 0;
    mutable std::mutex mu_;   // (mutable: visible_count and free_slots are const and lock it)
    std::unique_ptr<Io> io_;
    Stats st_;
};


}  // namespace strata::one

#if defined(STRATA_ONE_MOVER_HPP)
namespace strata::one::tier {

using FileStoreT = ExpertStoreT<os::StoreOs, IoQueueT<>>;

/* The data of the family: its files and the rows of its layers. */
struct FileRows {
    std::vector<std::string> files;          // the model files; Tier2Row::fd[r] is an index into this list
    std::vector<mover::Tier2Row> layers;     // one row for each layer: fd, off, stride and bytes of the 3 matrices of a body; tr, blob and file_size: the core sets them
    int n_exp = 0;                           // the bodies of each layer
};

/* MemAvailable of the PC in bytes (the form of ram_avail in dsv41/ds4_model.cu:282-296, without the cgroup limit); ~0: not known, then the store has no floor check. */
inline uint64_t mem_available_bytes() {
    std::FILE* f = std::fopen("/proc/meminfo", "r");
    if (f == nullptr) return ~uint64_t{0};
    char line[256];
    unsigned long long kb = 0;
    bool found = false;
    while (!found && std::fgets(line, sizeof line, f) != nullptr) found = std::sscanf(line, "MemAvailable: %llu kB", &kb) == 1;
    std::fclose(f);
    return found ? (uint64_t) kb * 1024u : ~uint64_t{0};
}

class FileStore {
public:
    struct Opt {
        uint64_t floor_bytes = FileStoreT::Cfg().floor_bytes;          // the RAM that the store leaves alone
        std::function<uint64_t()> ram_avail = mem_available_bytes;     // the live free memory
    };
    FileStore() = default;
    FileStore(const FileStore&) = delete;
    FileStore& operator=(const FileStore&) = delete;
    ~FileStore() { close(); }

    /* Makes the store of the rows. false: why names the row or the file; there is no store then. */
    bool open(const FileRows& r, const Opt& o, std::string* why) {
        close();
        const double gb = ::strata::one::one_store_env_gb();              // STRATA_ONE_STORE: the upper limit
        if (gb <= 0.0 && (!o.ram_avail || o.ram_avail() == ~uint64_t{0}))   // no floor check is possible: the family needs an explicit cap, or it keeps the mapped view
            return no(why, "the free memory of the PC is not known: set STRATA_ONE_STORE (a limit in GB) to start the store");
        if (r.files.empty() || r.layers.empty() || r.n_exp <= 0) return no(why, "no file, no layer or no body");
        std::vector<uint64_t> size(r.files.size());
        for (size_t i = 0; i < r.files.size(); ++i) {
            std::error_code ec;
            size[i] = (uint64_t) std::filesystem::file_size(r.files[i], ec);
            if (ec || size[i] == 0) return no(why, "cannot read the file " + r.files[i] + ": " + (ec ? ec.message() : "the file is empty"));
        }
        const auto up = [](uint64_t v) { return (v + os::kDirectAlign - 1) / os::kDirectAlign * os::kDirectAlign; };
        std::vector<FileStoreT::LayerGeo> geo(r.layers.size());
        uint64_t max_blob = 0;
        for (size_t l = 0; l < r.layers.size(); ++l) {
            mover::Tier2Row t = r.layers[l];
            t.tr[0] = 0;                                                   // the places in a slot: the gap that the aligned reads need
            t.tr[1] = up(t.bytes[0] + FileStoreT::kSlack);
            t.tr[2] = up(t.tr[1] + t.bytes[1] + FileStoreT::kSlack);
            t.blob = t.tr[2] + t.bytes[2];
            for (int m = 0; m < 3; ++m) {
                if (t.fd[m] < 0 || (size_t) t.fd[m] >= r.files.size()) return no(why, "layer " + std::to_string(l) + ": matrix " + std::to_string(m) + " names no file");
                t.file_size[m] = size[(size_t) t.fd[m]];
            }
            char w[64];
            if (mover::tier2_geo(&geo[l], r.n_exp, t, FileStoreT::kSlack, w, sizeof w) != 0)
                return no(why, "layer " + std::to_string(l) + ": the row " + w + " is wrong for the file " + r.files[(size_t) t.fd[0]]);
            if (t.blob > max_blob) max_blob = t.blob;
        }
        for (const std::string& path : r.files) {
            const os::fd_t p = os::open_par(path);
            if (p == os::kBadFd) {
                close();
                return no(why, "cannot open the file " + path);
            }
            pfds_.push_back(p);
            dfds_.push_back(os::open_direct(path));   // (kBadFd: the queue reads this file through the page cache)
        }
        const uint64_t slot = up(max_blob + 2 * FileStoreT::kSlack);      // the slot of the store (core/one_store.hpp init)
        const uint64_t all = slot * (uint64_t) r.n_exp * (uint64_t) r.layers.size();
        FileStoreT::Cfg c;
        c.budget_bytes = (size_t) (gb > 0.0 && gb * 1073741824.0 < (double) all ? gb * 1073741824.0 : (double) all);
        c.floor_bytes = (size_t) o.floor_bytes;
        c.ram_avail = o.ram_avail;
        std::unique_ptr<FileStoreT> s(new FileStoreT());
        const bool ok_init = s->init(c, geo, dfds_, pfds_);
        if (!ok_init || s->slots_allocated() == 0) {
            const std::string text = "the store did not start (the budget " + std::to_string((unsigned long long) c.budget_bytes) + " bytes, one slot " + std::to_string((unsigned long long) slot) + " bytes" +
                                     (ok_init ? ", 0 slots allocated under the floor" : "") + ")";
            s.reset();
            close();
            return no(why, text);
        }
        st_ = std::move(s);
        std::fprintf(stderr, "[one-store] the core store over the model files: %zu slots at most of %zu bytes (%llu bodies of %zu layers), floor %llu MiB\n", st_->slots_max(), st_->slot_bytes(),
                     (unsigned long long) r.n_exp * (unsigned long long) r.layers.size(), r.layers.size(), (unsigned long long) (o.floor_bytes >> 20));
        state_store() = st_.get();
        strata_one_sync_add(state_sync);
        return true;
    }
    /* The core store; nullptr: there is none. */
    FileStoreT* get() const { return st_.get(); }
    void close() {
        if (st_ != nullptr && state_store() == st_.get()) {
            state_sync();   // the last numbers stay in the STATE table
            state_store() = nullptr;
        }
        st_.reset();        // the store (and its reads) before the files
        for (os::fd_t f : pfds_) os::close_fd(f);
        for (os::fd_t f : dfds_) os::close_fd(f);
        pfds_.clear();
        dfds_.clear();
    }

private:
    static bool no(std::string* why, const std::string& s) {
        if (why != nullptr) *why = s;
        return false;
    }
    static FileStoreT*& state_store() {   // the store of the STATE group (a build links one family, so one store)
        static FileStoreT* p = nullptr;
        return p;
    }
    static void state_sync() {
        const FileStoreT* s = state_store();
        if (s == nullptr) return;
        const auto& st = s->stats();
        strata_one_state_group_via("store");
        strata_one_state_num("store", "slots_max", (long long) s->slots_max());
        strata_one_state_num("store", "slots", (long long) s->slots_allocated());
        strata_one_state_num("store", "hits", st.hits.load());
        strata_one_state_num("store", "misses", st.misses.load());
        strata_one_state_num("store", "bytes_read", st.bytes_read.load());
        strata_one_state_num("store", "no_slot", st.no_slot.load());
        strata_one_state_num("store", "fails", st.fails.load());
        strata_one_state_num("store", "evictions", st.evictions.load());
    }

    std::vector<os::fd_t> pfds_, dfds_;
    std::unique_ptr<FileStoreT> st_;
};

}  // namespace strata::one::tier
#endif
