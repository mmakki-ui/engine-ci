// SPDX-License-Identifier: MIT
// Copyright (c) 2023-2026 The ggml authors
// Copyright (c) 2026 Harin Mani Karri
// Copyright (c) 2026 Strata Contributors
//
// engine/src/inkling2/ink_cold_store.hpp - 3-Tier NVMe Streaming ColdStore for `strata-inkling`
// Unlocks first-class `GPU + SSD` Only (bounded 1-2 GiB pinned DMA ring, 0 OS swap) and
// `CPU + SSD` Only (bounded RAM LRU + O_DIRECT/FILE_FLAG_NO_BUFFERING + proj_ready[3] overlap).

#pragma once

#include "strata/core/moe_wave_plan.hpp"
#include "strata/core/ssd_stream_scheduler.hpp"
#include "strata/platform/direct_file.hpp"

#include "../one/core/one_core.hpp"   // strata_one_env (U10b: the switch check runs on every OS)
#include "../one/core/one_state.hpp"  // U10b2: strata_one_state_str (the STATE group "store", via=one)

#include <algorithm>
#include <cmath>
#include <limits>
#include <atomic>
#include <chrono>
#include <thread>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <cerrno>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

// U10b (FABLE-PLAN-2040 19.11 U10b): the cold store of Inkling2 on the core store (one/core/one_store.hpp, the DeepSeek store body).
// Switch STRATA_ONE_STORE=<gb> (> 0): the experts that the RAM tier does not hold go through strata::one::ExpertStoreT
// (the core OS layer one_os.hpp and the core queue one_io.hpp, unit IO-MOVE). Unset, empty or 0: the parent body of this file, byte for byte.
// A value that is not a number exits 2. A call of open() with a custom allocator (the pinned DMA ring of the CUDA and HIP backends) or
// without the expert layout (dir_index_of, n_experts) keeps the parent body: see REPORT U10b, open point 1.
#if defined(__linux__)
#include "../one/core/one_io.hpp"      // IO-MOVE: the read queue of the store (IoQueueT) and, through it, the OS calls (one_os.hpp)
#include "../one/core/one_store.hpp"   // U10b: the core store (ExpertStoreT)
#include "../one/core/one_store_cap.hpp"
#define INK_COLD_ONE_STORE 1
#endif

namespace ink2 {

/// U10b2: the GPU backend gives the core store two calls, host register and host unregister (the DeepSeek form: Cfg::dma_pin / dma_unpin,
/// one_store.hpp:88-89). The core store owns the ring memory; the backend only registers it with its driver.
using InkDmaPinFn   = std::function<bool(void* host, size_t bytes)>;
using InkDmaUnpinFn = std::function<void(void* host)>;

struct InkColdExpertDesc {
    uint64_t file_off   = 0;   ///< absolute file offset in .strata (sections[4].file_offset + body_offset)
    uint32_t body_bytes = 0;
    uint32_t dn_off     = 0;
    uint8_t  gu_code    = 0;
    uint8_t  dn_code    = 0;
};

/// STRATA_ONE_STORE: true when the core store carries the cold experts. Not a finite number >= 0: exit 2.
/// Checked on every backend and every OS, so that a bad value is never ignored.
inline bool ink_one_store_on() {
    const char* v = strata_one_env("STRATA_ONE_STORE");
    if (v == nullptr || *v == 0) return false;
    char* end = nullptr;
    const double gb = std::strtod(v, &end);
    if (end == v || *end != 0 || !std::isfinite(gb) || !(gb >= 0.0)) {
        std::fprintf(stderr, "STRATA_ONE_STORE=%s: not a finite number of GB (>= 0). Exit 2.\n", v);
        std::exit(2);
    }
    return gb > 0.0;
}

#ifdef INK_COLD_ONE_STORE

/// IO-MOVE: the one old switch name that this store read before the move (it took it with the DeepSeek OS layer): kept, no change of
/// behaviour. On Linux it is the only name that the queue and the OS calls read. No store slot of this family holds a converted matrix
/// and it writes no checksum: the hooks of the core base (empty) are its hooks.
struct InkIoHooks : strata::one::IoHooks {
    static constexpr const char* io_stats = "DS4_IO_STATS";
};

/// The cold store of Inkling2 on strata::one::ExpertStoreT: the same calls as InkColdStore, each one a call of the core store.
/// An expert is one matrix of body_bytes (gate+up | down, as the file holds it); key = index in the expert directory.
class InkOneStore {
public:
    using S = strata::one::ExpertStoreT<strata::one::os::StoreOs, strata::one::IoQueueT<InkIoHooks>>;
    InkOneStore() = default;
    ~InkOneStore() {
        idle_.stop();   // (the preloader calls into s_)
        s_.reset();
        if (dfd_ != strata::one::os::kBadFd) strata::one::os::close_fd(dfd_);
        if (pfd_ != strata::one::os::kBadFd) strata::one::os::close_fd(pfd_);
    }
    InkOneStore(const InkOneStore&) = delete;
    InkOneStore& operator=(const InkOneStore&) = delete;

    bool open(const std::string& path, const std::vector<InkColdExpertDesc>& descs, size_t max_expert_bytes, size_t budget_bytes,
              int n_readers, std::string& err, const std::vector<int>& dir_index_of, int n_experts,
              InkDmaPinFn dma_pin = nullptr, InkDmaUnpinFn dma_unpin = nullptr) {
        if (max_expert_bytes == 0 || n_experts <= 0 || dir_index_of.empty()) {
            err = "InkOneStore: no expert layout";
            return false;
        }
        const size_t n_layers = dir_index_of.size() / (size_t) n_experts;
        key_layer_.assign(descs.size(), -1);
        key_e_.assign(descs.size(), -1);
        std::vector<S::LayerGeo> geo(n_layers);
        for (size_t l = 0; l < n_layers; ++l) {
            S::LayerGeo& g = geo[l];
            g.n_exp = n_experts;
            g.blob = max_expert_bytes;
            for (int r = 0; r < 3; ++r) {   // (matrix 0 = the whole body; 1 and 2 have 0 bytes: not read)
                g.file[r] = 0;
                g.e_off[r].assign((size_t) n_experts, 0);
                g.e_len[r].assign((size_t) n_experts, 0);
            }
            for (int e = 0; e < n_experts; ++e) {
                const int di = dir_index_of[l * (size_t) n_experts + (size_t) e];
                if (di < 0 || (size_t) di >= descs.size()) continue;
                key_layer_[(size_t) di] = (int) l;
                key_e_[(size_t) di] = e;
                for (int r = 0; r < 3; ++r) g.e_off[r][(size_t) e] = descs[(size_t) di].file_off;
                g.e_len[0][(size_t) e] = descs[(size_t) di].body_bytes;
            }
        }
        pfd_ = strata::one::os::open_par(path);
        if (pfd_ == strata::one::os::kBadFd) {
            err = "InkOneStore: cannot open " + path;
            return false;
        }
        dfd_ = strata::one::os::open_direct(path);
        direct_ = dfd_ != strata::one::os::kBadFd;
        // the slot rule of the parent: 16 slots at least, 4096 at most (a slot holds the largest expert plus the aligned spans)
        const size_t slot_bytes = (max_expert_bytes + 2 * S::kSlack + 4095) & ~(size_t) 4095;
        const size_t n = std::min<size_t>(std::max<size_t>(16, budget_bytes / slot_bytes), 4096);
        S::Cfg cfg;
        cfg.threads = std::max(1, std::min(8, n_readers > 0 ? n_readers : 4));
        cfg.budget_bytes = n * slot_bytes;
        cfg.floor_bytes = 0;   // (the caller sized the ring: no RAM floor of the DeepSeek store)
        cfg.policy = S::kLru;
        if (dma_pin) {   // U10b2: the GPU backend's ring was pinned memory: the whole arena is registered, once, at the start (never while a kernel runs)
            cfg.dma_pin = std::move(dma_pin);
            cfg.dma_unpin = std::move(dma_unpin);
            cfg.dma_max_bytes = cfg.budget_bytes;
        }
        s_.reset(new S());
        if (!s_->init(cfg, geo, {dfd_}, {pfd_})) {
            err = "InkOneStore: the store did not start (" + std::to_string(cfg.budget_bytes >> 20) + " MiB)";
            s_.reset();
            return false;
        }
        n_slots_ = (int) s_->slots_max();
        pool_bytes_ = s_->slots_max() * s_->slot_bytes();
        owed_.reset(new std::atomic<int>[(size_t) n_slots_]);
        for (int i = 0; i < n_slots_; ++i) owed_[(size_t) i].store(0, std::memory_order_relaxed);
        dma_slots_ = cfg.dma_pin ? (int) s_->dma_slots() : -1;
        strata_one_state_str("store", "via", "one");   // U10b2: the STATE record of the run says the store is the core store
        return true;
    }
    /// -1: no registration asked for (the CPU backend). Else the slots of the ring that the GPU driver holds registered.
    int dma_slots() const noexcept { return dma_slots_; }
    bool is_direct() const noexcept { return direct_; }
    int num_slots() const noexcept { return n_slots_; }
    size_t pool_bytes() const noexcept { return pool_bytes_; }

    const uint8_t* try_pin_resident(int key, int& out_slot) {
        if (!valid(key)) return nullptr;
        const int s = s_->pin_ready(key_layer_[(size_t) key], key_e_[(size_t) key]);
        if (s < 0) return nullptr;
        out_slot = s;
        return s_->slot_mat_s4(s, 0);
    }
    const uint8_t* demand_begin(int key, int /*layer*/, uint64_t /*gen*/, int& out_slot) {
        idle_.notify_active();
        out_slot = -1;
        if (!valid(key)) return nullptr;
        const int e = key_e_[(size_t) key];
        std::vector<char> ok;
        std::vector<int> sl;
        for (int attempt = 0; attempt < 200; ++attempt) {   // (the parent's wait: every slot busy with a read)
            s_->begin(key_layer_[(size_t) key], &e, 1, ok, sl);
            if (sl[0] >= 0) {
                out_slot = sl[0];
                return s_->slot_mat_s4(sl[0], 0);
            }
            std::this_thread::sleep_for(std::chrono::microseconds(100));
        }
        return nullptr;
    }
    const uint8_t* demand_wait(int key, int layer, uint64_t gen, int& out_slot) {
        const uint8_t* p = demand_begin(key, layer, gen, out_slot);
        if (!p || out_slot < 0) return nullptr;
        if (!wait_slot(out_slot)) {   // (the store has given the pin back on a failed read)
            out_slot = -1;
            return nullptr;
        }
        return p;
    }
    /// The store counts one read for the body: gate+up and down are ready together (the parent's split wait is one wait here).
    /// A caller of demand_begin unpins after a failed wait too (the parent rule). The core store has given the pin back already on a failed
    /// read (U10b fix 2), so a second unpin would take the pin of the next owner of the slot. owed_[slot] counts the unpins that are owed (one per failed wait); each one is not passed on.
    bool wait_gate_up(int slot) { return wait_slot(slot, true); }
    bool wait_down(int slot) { return wait_slot(slot, true); }
    void unpin_slot(int slot) {
        if (slot < 0 || slot >= n_slots_) return;
        int n = owed_[(size_t) slot].load(std::memory_order_acquire);
        while (n > 0) if (owed_[(size_t) slot].compare_exchange_weak(n, n - 1, std::memory_order_acq_rel)) return;
        s_->unpin(slot);
    }
    void prefetch_hint(int key, int /*layer*/, uint64_t /*gen*/) {
        if (valid(key)) s_->prefetch(key_layer_[(size_t) key], key_e_[(size_t) key]);
    }
    bool insert_from_copyback(int key, const uint8_t* src, size_t bytes) {
        if (!src || bytes == 0 || !valid(key)) return false;
        const int l = key_layer_[(size_t) key], e = key_e_[(size_t) key];
        uint8_t* d = s_->put_begin(l, e);
        if (d == nullptr) return s_->find(l, e) >= 0;   // (here already: true; no slot: false, as the parent)
        std::memcpy(d, src, std::min(bytes, s_->max_blob()));
        s_->put_done(l, e, true);
        return true;
    }
    /// The parent drops the guesses of a layer by their generation. The core store has no generation: a stale guess stays in its slot, the
    /// first demand that needs the slot takes it (an unpinned ready slot). Nothing to do.
    /// U10b fix: the adapter keeps the last generation. When a new step starts (gen changes), the guesses that still wait in the queue are
    /// dropped unread (cancel_stale: the slots free). A guess that is already read stays until a demand takes it. An idle fill that still
    /// waits is dropped too (best effort).
    void drop_stale(int /*layer*/, uint64_t gen) {
        const uint64_t prev = last_gen_.exchange(gen, std::memory_order_relaxed);
        if (prev != gen && s_->any_guess()) s_->cancel_stale(std::numeric_limits<int>::max());
    }
    void start_idle_preloader(std::vector<int> preload_keys, int idle_ms) {
        idle_keys_ = std::move(preload_keys);
        idle_cursor_.store(0, std::memory_order_relaxed);
        idle_.start([this](const std::atomic<bool>& should_yield) -> bool {
            if (should_yield.load(std::memory_order_acquire)) return false;
            const size_t idx = idle_cursor_.fetch_add(1, std::memory_order_relaxed);
            if (idx >= idle_keys_.size() || (int) idx >= std::max(1, n_slots_ - 4)) return false;   // (never fill the last 4 slots)
            const int key = idle_keys_[idx];
            if (valid(key)) s_->prefetch(key_layer_[(size_t) key], key_e_[(size_t) key]);
            return true;
        }, idle_ms);
    }
    void notify_active() noexcept { idle_.notify_active(); }
    void notify_idle() noexcept { idle_.notify_idle(); }
    uint64_t hits() const noexcept { return (uint64_t) s_->stats().hits.load(std::memory_order_relaxed); }
    uint64_t misses() const noexcept { return (uint64_t) s_->stats().misses.load(std::memory_order_relaxed); }
    uint64_t evictions() const noexcept { return (uint64_t) s_->stats().evictions.load(std::memory_order_relaxed); }
    uint64_t cancelled() const noexcept { return (uint64_t) s_->stats().cancelled.load(std::memory_order_relaxed); }
    uint64_t fails() const noexcept { return (uint64_t) s_->stats().fails.load(std::memory_order_relaxed); }

private:
    bool valid(int key) const { return key >= 0 && (size_t) key < key_layer_.size() && key_layer_[(size_t) key] >= 0; }
    bool wait_slot(int slot, bool caller_unpins = false) {
        if (slot < 0 || slot >= n_slots_) return false;
        std::vector<int> sl{slot};
        std::vector<char> ok(1, 0);
        const bool good = s_->wait_slots(sl, ok, 0, 1);
        if (!good && caller_unpins) owed_[(size_t) slot].fetch_add(1, std::memory_order_acq_rel);
        return good;
    }
    strata::one::os::fd_t pfd_ = strata::one::os::kBadFd, dfd_ = strata::one::os::kBadFd;
    bool direct_ = false;
    int n_slots_ = 0;
    size_t pool_bytes_ = 0;
    std::vector<int> key_layer_, key_e_;   // directory index -> (layer, expert)
    strata::core::IdlePreloader idle_;
    std::vector<int> idle_keys_;
    std::atomic<size_t> idle_cursor_{0};
    std::atomic<uint64_t> last_gen_{0};
    std::unique_ptr<std::atomic<int>[]> owed_;   // slot -> number of failed waits whose pin is back and whose caller unpin is still to come
    int dma_slots_ = -1;
    std::unique_ptr<S> s_;
};
#else
/// (not Linux: the parent body only; the same names so InkColdStore compiles)
class InkOneStore {
public:
    bool open(const std::string&, const std::vector<InkColdExpertDesc>&, size_t, size_t, int, std::string&, const std::vector<int>&, int, InkDmaPinFn = nullptr, InkDmaUnpinFn = nullptr) { return false; }
    int dma_slots() const noexcept { return -1; }
    bool is_direct() const noexcept { return false; }
    int num_slots() const noexcept { return 0; }
    size_t pool_bytes() const noexcept { return 0; }
    const uint8_t* try_pin_resident(int, int&) { return nullptr; }
    const uint8_t* demand_begin(int, int, uint64_t, int&) { return nullptr; }
    const uint8_t* demand_wait(int, int, uint64_t, int&) { return nullptr; }
    bool wait_gate_up(int) { return false; }
    bool wait_down(int) { return false; }
    void unpin_slot(int) {}
    void prefetch_hint(int, int, uint64_t) {}
    bool insert_from_copyback(int, const uint8_t*, size_t) { return false; }
    void drop_stale(int, uint64_t) {}
    void start_idle_preloader(std::vector<int>, int) {}
    void notify_active() noexcept {}
    void notify_idle() noexcept {}
    uint64_t hits() const noexcept { return 0; }
    uint64_t misses() const noexcept { return 0; }
    uint64_t evictions() const noexcept { return 0; }
    uint64_t cancelled() const noexcept { return 0; }
    uint64_t fails() const noexcept { return 0; }
};
#endif  // INK_COLD_ONE_STORE

/// Bounded LRU + 2-Priority Late-Binding Chunked O_DIRECT / FILE_FLAG_NO_BUFFERING ColdStore
/// for `strata-inkling` CPU, CUDA, and HIP backends.
class InkColdStore {
public:
    using AllocFn = std::function<uint8_t*(size_t bytes)>;
    using FreeFn  = std::function<void(uint8_t* ptr)>;

    InkColdStore() = default;
    ~InkColdStore() { close(); }

    InkColdStore(const InkColdStore&) = delete;
    InkColdStore& operator=(const InkColdStore&) = delete;

    /// Open `strata_path` for unbuffered NVMe streaming into a bounded LRU cache of `budget_bytes`.
    /// Pass custom `alloc_fn`/`free_fn` (e.g., `cudaHostAlloc` / `cudaFreeHost`) for pinned GPU DMA rings.
    /// U10b2: with STRATA_ONE_STORE on and an expert layout, the core store owns the ring and alloc_fn / free_fn are not used: the GPU backend gives
    /// dma_pin / dma_unpin (host register / unregister) instead. An alloc_fn without dma_pin keeps the parent body.
    bool open(const std::string& strata_path,
              std::vector<InkColdExpertDesc> descs,
              size_t max_expert_bytes,
              size_t budget_bytes,
              int n_readers,
              std::string& err,
              AllocFn alloc_fn = nullptr,
              FreeFn free_fn = nullptr,
              const std::vector<int>* dir_index_of = nullptr,   // U10b: the expert layout (dir_index_of[layer * n_experts + e] -> key)
              int n_experts = 0,
              InkDmaPinFn dma_pin = nullptr,
              InkDmaUnpinFn dma_unpin = nullptr) {
        close();
        if (max_expert_bytes == 0) {
            err = "InkColdStore: max_expert_bytes is 0";
            return false;
        }
        const bool switch_on = ink_one_store_on();   // (first: a bad value exits 2 on every backend)
#ifdef INK_COLD_ONE_STORE
        const bool want_one = switch_on;
#else
        const bool want_one = false;   // not Linux: InkOneStore is a stub, the parent body opens
        if (switch_on) std::fprintf(stderr, "[ink-cold] STRATA_ONE_STORE is set: this OS keeps the parent cold store\n");
#endif
        const bool one_layout = dir_index_of != nullptr && n_experts > 0;
        const bool one_ring = !alloc_fn || dma_pin;   // (a custom ring with no register call: the parent body, as before)
        if (want_one && !(one_layout && one_ring))
            std::fprintf(stderr, "[ink-cold] STRATA_ONE_STORE is set: this backend keeps the parent cold store (pinned ring or no expert layout)\n");
        if (want_one && one_layout && one_ring) {   // U10b: the core store carries the experts (U10b2: it owns the ring, the backend registers it)
            auto o = std::make_unique<InkOneStore>();
            if (!o->open(strata_path, descs, max_expert_bytes, budget_bytes, n_readers, err, *dir_index_of, n_experts, std::move(dma_pin), std::move(dma_unpin))) return false;
            one_ = std::move(o);
            open_ = true;
            return true;
        }
        descs_ = std::move(descs);
        alloc_fn_ = std::move(alloc_fn);
        free_fn_  = std::move(free_fn);

#ifdef _WIN32
        DWORD flags = FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS | FILE_FLAG_NO_BUFFERING;
        h_ = CreateFileA(strata_path.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr,
                         OPEN_EXISTING, flags, nullptr);
        if (h_ != INVALID_HANDLE_VALUE) {
            direct_ = true;
            FILE_STORAGE_INFO fsi{};
            if (GetFileInformationByHandleEx(h_, FileStorageInfo, &fsi, sizeof(fsi))) {
                const size_t phys = fsi.PhysicalBytesPerSectorForPerformance
                    ? static_cast<size_t>(fsi.PhysicalBytesPerSectorForPerformance)
                    : static_cast<size_t>(fsi.LogicalBytesPerSector);
                sector_align_ = strata::platform::round_up_sector_alignment(phys);
            }
        } else {
            direct_ = false;
            flags = FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS;
            h_ = CreateFileA(strata_path.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr,
                             OPEN_EXISTING, flags, nullptr);
            if (h_ == INVALID_HANDLE_VALUE) {
                err = "InkColdStore: cannot open " + strata_path;
                return false;
            }
        }
#else
#if defined(O_DIRECT)
        fd_ = ::open(strata_path.c_str(), O_RDONLY | O_DIRECT);
#else
        fd_ = -1;
#endif
        if (fd_ >= 0) {
            direct_ = true;
            sector_align_ = 4096;
        } else {
            direct_ = false;
            fd_ = ::open(strata_path.c_str(), O_RDONLY);
            if (fd_ < 0) {
                err = "InkColdStore: cannot open " + strata_path;
                return false;
            }
#if defined(__APPLE__) && defined(F_NOCACHE)
            (void)::fcntl(fd_, F_NOCACHE, 1);
            sector_align_ = 4096;
#endif
        }
#endif
        // Each slot stores one expert aligned up to `sector_align_` plus one trailing sector for unaligned file offsets!
        const size_t align = std::max<size_t>(4096u, sector_align_);
        slot_stride_ = ((max_expert_bytes + align * 2u - 1u) / align) * align;
        // Minimum 16 slots so Top-8 + prefetch + double-buffering never thrash.
        const size_t min_slots = 16u;
        const size_t want_slots = std::max(min_slots, budget_bytes / slot_stride_);
        n_slots_ = static_cast<int>(std::min<size_t>(want_slots, 4096u));
        pool_bytes_ = static_cast<size_t>(n_slots_) * slot_stride_;

        if (alloc_fn_) {
            pool_ = alloc_fn_(pool_bytes_);
            custom_alloc_ = true;
        } else {
#ifdef _WIN32
            pool_ = static_cast<uint8_t*>(VirtualAlloc(nullptr, pool_bytes_, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE));
#else
            void* p = nullptr;
            if (posix_memalign(&p, align, pool_bytes_) == 0) pool_ = static_cast<uint8_t*>(p);
#endif
            custom_alloc_ = false;
        }
        if (!pool_) {
            close();
            err = "InkColdStore: failed to allocate " + std::to_string(pool_bytes_ >> 20) + " MiB cold ring";
            return false;
        }
        slots_.assign(static_cast<size_t>(n_slots_), Slot{});

        const int nr = std::max(1, std::min(8, n_readers > 0 ? n_readers : 4));
        sched_.start(
            nr, n_slots_,
            [this](int /*file_idx*/, uint64_t off, uint8_t* dst, size_t len) -> bool {
                return read_raw(off, dst, len);
            },
            [this](const strata::core::StreamExpertReq& req, int& out_slot, uint8_t*& out_dst) -> bool {
                return bind_prefetch_slot(req.key, out_slot, out_dst);
            },
            [this](const strata::core::StreamExpertReq& req, bool ok, bool /*was_pf*/) {
                if (req.slot >= 0 && req.slot < n_slots_) {
                    std::lock_guard<std::mutex> lk(mu_);
                    auto& sl = slots_[static_cast<size_t>(req.slot)];
                    if (sl.io_active > 0) sl.io_active--;
                    if (!ok && sl.key == req.key) {
                        where_.erase(sl.key);
                        sl.key = -1;
                        sl.prefetch = false;
                    }
                }
            });
        open_ = true;
        return true;
    }

    void close() {
        one_.reset();
        idle_.stop();
        sched_.stop();
        {
            std::lock_guard<std::mutex> lk(mu_);
            where_.clear();
            slots_.clear();
            n_slots_ = 0;
        }
        if (pool_) {
            if (custom_alloc_ && free_fn_) {
                free_fn_(pool_);
            } else {
#ifdef _WIN32
                VirtualFree(pool_, 0, MEM_RELEASE);
#else
                std::free(pool_);
#endif
            }
            pool_ = nullptr;
            pool_bytes_ = 0;
        }
#ifdef _WIN32
        if (h_ != INVALID_HANDLE_VALUE) { CloseHandle(h_); h_ = INVALID_HANDLE_VALUE; }
#else
        if (fd_ >= 0) { ::close(fd_); fd_ = -1; }
#endif
        open_ = false;
    }

    bool is_open() const noexcept { return open_; }
    bool is_direct() const noexcept { return one_ ? one_->is_direct() : direct_; }
    int num_slots() const noexcept { return one_ ? one_->num_slots() : n_slots_; }
    size_t pool_bytes() const noexcept { return one_ ? one_->pool_bytes() : pool_bytes_; }
    /// U10b2: slots of the core store's ring that the GPU driver holds registered (-1: the core store is not in use or no registration was asked for).
    int dma_slots() const noexcept { return one_ ? one_->dma_slots() : -1; }
    bool via_one_store() const noexcept { return one_ != nullptr; }   // U10b: the core store carries the experts
    size_t sector_align() const noexcept { return sector_align_; }

    /// Return current pinned pointer if `key` is already resident in the cold ring (and bump LRU tick), else nullptr.
    /// Caller MUST call `unpin_slot(slot)` when finished using the returned pointer.
    const uint8_t* try_pin_resident(int key, int& out_slot) {
        if (one_) return one_->try_pin_resident(key, out_slot);
        std::lock_guard<std::mutex> lk(mu_);
        auto it = where_.find(key);
        if (it == where_.end()) return nullptr;
        const int s = it->second;
        auto& sl = slots_[static_cast<size_t>(s)];
        sl.pin++;
        sl.tick = ++tick_;
        out_slot = s;
        hits_.fetch_add(1, std::memory_order_relaxed);
        return pool_ + static_cast<size_t>(s) * slot_stride_ + sl.head_pad;
    }

    /// Acquire/start a demand read for `key` (returns bound slot + pointer immediately; caller waits on
    /// `slot_state(slot)->wait_gate_up()` / `wait_down()` or `wait_all()`!).
    /// If already resident, marks all projections ready immediately with zero I/O.
    /// If already queued/in-flight as prefetch, promotes it to demand without duplicate I/O!
    const uint8_t* demand_begin(int key, int layer, uint64_t gen, int& out_slot) {
        if (one_) return one_->demand_begin(key, layer, gen, out_slot);
        idle_.notify_active();
        if (key < 0 || static_cast<size_t>(key) >= descs_.size()) {
            out_slot = -1;
            return nullptr;
        }
        const auto& d = descs_[static_cast<size_t>(key)];
        const size_t align = std::max<size_t>(4096u, sector_align_);
        const uint64_t aligned_off = d.file_off & ~(static_cast<uint64_t>(align) - 1u);
        const size_t head_pad = static_cast<size_t>(d.file_off - aligned_off);
        const size_t read_len = ((head_pad + d.body_bytes + align - 1u) / align) * align;

        int slot = -1;
        bool need_io = false;
        int dead_waits = 0;   // U10b2: bound of the dead-binding wait (50000 x 100 us = 5 s; the parent had no such wait)
        for (int attempt = 0; attempt < 200; ++attempt) {
            bool dead_binding = false;
            {
                std::lock_guard<std::mutex> lk(mu_);
                auto it = where_.find(key);
                if (it != where_.end() && read_failed_locked(it->second)) {
                    // U10b2 (store_test flake): the key is bound to a read that failed or that drop_stale cancelled, and the completion has not
                    // yet removed the binding. A demand that took it would wait on a read that is dead. The completion always comes (it
                    // follows the failed flag in the scheduler), so this loop waits for it. This wait does not count against the 200 attempts.
                    dead_binding = true;
                } else if (it != where_.end()) {
                    const int s = it->second;
                    auto& sl = slots_[static_cast<size_t>(s)];
                    // If it was an in-flight or queued prefetch, promote priority!
                    const bool promoted = sched_.promote_to_demand(key, s, pool_ + static_cast<size_t>(s) * slot_stride_);
                    if (sl.prefetch && sl.io_active > 0 && !promoted) {
                        // U10b2: a bound prefetch (over 512 KiB, preempted into q_prefetch_) was dropped by drop_stale before
                        // promote_to_demand took sched_.mu_, and its completion has not yet removed where_[key]. Wait for it.
                        dead_binding = true;
                    } else {
                        slot = s;
                        sl.prefetch = false;
                        sl.pin++;
                        sl.tick = ++tick_;
                        hits_.fetch_add(1, std::memory_order_relaxed);
                        out_slot = slot;
                        return pool_ + static_cast<size_t>(slot) * slot_stride_ + sl.head_pad;
                    }
                }
                if (!dead_binding) slot = evict_lru_locked();
                if (!dead_binding && slot >= 0) {
                    auto& sl = slots_[static_cast<size_t>(slot)];
                    if (sl.key >= 0) where_.erase(sl.key);
                    sl.key = key;
                    sl.tick = ++tick_;
                    sl.pin = 1;
                    sl.io_active++;
                    sl.head_pad = head_pad;
                    sl.prefetch = false;
                    if (auto* st = sched_.slot_state(slot)) st->reset_for_load(key);
                    where_[key] = slot;
                    need_io = true;
                    misses_.fetch_add(1, std::memory_order_relaxed);
                    break;
                }
            }
            if (dead_binding && ++dead_waits < 50000) --attempt;   // (past the bound the wait counts as an attempt, so the parent's limit ends it)
            // All unpinned slots currently have active I/O: wait briefly for an in-flight read to finish!
            std::this_thread::sleep_for(std::chrono::microseconds(100));
        }
        if (slot < 0) {
            out_slot = -1;
            return nullptr;
        }
        out_slot = slot;
        if (need_io) {
            uint8_t* base = pool_ + static_cast<size_t>(slot) * slot_stride_;
            const size_t dn_split = (d.dn_off > 0 && d.dn_off < d.body_bytes) ? (head_pad + d.dn_off) : 0;
            auto req = strata::core::StreamExpertReq::make_contiguous_split(
                key, layer, gen, slot, base, 0, aligned_off, read_len, dn_split, align);
            // U10b2: enqueue_demand answers false, and queues nothing, when a prefetch of this key is still listed in flight on this very slot
            // ("already reading into it"). The slot is ours as a miss, so no live prefetch can read into it: that prefetch has been cancelled or has
            // failed, its completion hook has freed the slot, and only its entry in the scheduler's in-flight list (removed after the hook) is left.
            // Taking the false answer as done leaves the slot pending for ever. The entry goes in a few microseconds: ask again.
            // Bound: 20000 tries (about 4 s). Past it the slot is given back and the call fails as when no slot is free.
            int tries = 0;
            while (!sched_.enqueue_demand(req)) {
                if (++tries >= 20000) {
                    std::lock_guard<std::mutex> lk(mu_);
                    auto& sl = slots_[static_cast<size_t>(slot)];
                    if (sl.key == key) { where_.erase(key); sl.key = -1; }
                    if (sl.io_active > 0) sl.io_active--;
                    if (sl.pin > 0) sl.pin--;
                    out_slot = -1;
                    return nullptr;
                }
                std::this_thread::sleep_for(std::chrono::microseconds(tries < 10 ? 20 : 200));
            }
        }
        return pool_ + static_cast<size_t>(slot) * slot_stride_ + head_pad;
    }

    /// Synchronous convenience: demand-load `key`, wait for all projections, return pinned pointer.
    /// Caller MUST call `unpin_slot(out_slot)` after using the bytes!
    const uint8_t* demand_wait(int key, int layer, uint64_t gen, int& out_slot) {
        if (one_) return one_->demand_wait(key, layer, gen, out_slot);
        for (;;) {
            const uint8_t* p = demand_begin(key, layer, gen, out_slot);
            if (!p || out_slot < 0) return nullptr;
            auto* st = sched_.slot_state(out_slot);
            if (st == nullptr || st->wait_all()) return p;
            // U10b2 (store_test flake): the read can fail for two causes. A guess that drop_stale cancelled after this demand took it has the
            // slot flag `cancelled` set. A real read error does not set it. The flag is read while this demand still holds its pin: a pinned slot
            // is not bound again, so nothing clears the flag before this read. (The scheduler's io_errors count is not used: it moves after the
            // waiter wakes.) Only a cancelled guess is tried again: the new demand reads into a slot of its own, and a demand read is never
            // cancelled. A real error returns nullptr, as the parent did.
            const bool was_cancelled = st->cancelled.load(std::memory_order_acquire);
            unpin_slot(out_slot);
            out_slot = -1;
            if (!was_cancelled) return nullptr;
        }
    }

    /// Wait only for gate+up projections so CPU compute can start while `down` finishes NVMe read!
    bool wait_gate_up(int slot) const noexcept {
        if (one_) return one_->wait_gate_up(slot);
        if (const auto* st = sched_.slot_state(slot)) return st->wait_gate_up();
        return false;
    }

    /// Wait for `down` projection after gate+up compute completes!
    bool wait_down(int slot) const noexcept {
        if (one_) return one_->wait_down(slot);
        if (const auto* st = sched_.slot_state(slot)) return st->wait_down();
        return false;
    }

    void unpin_slot(int slot) {
        if (one_) { one_->unpin_slot(slot); return; }
        if (slot < 0 || slot >= n_slots_) return;
        std::lock_guard<std::mutex> lk(mu_);
        auto& sl = slots_[static_cast<size_t>(slot)];
        if (sl.pin > 0) sl.pin--;
    }

    /// Enqueue a late-binding 512 KiB chunked speculative prefetch for future layer `layer`.
    void prefetch_hint(int key, int layer, uint64_t gen) {
        if (one_) { one_->prefetch_hint(key, layer, gen); return; }
        if (!open_ || key < 0 || static_cast<size_t>(key) >= descs_.size()) return;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (where_.find(key) != where_.end()) return;
        }
        const auto& d = descs_[static_cast<size_t>(key)];
        const size_t align = std::max<size_t>(4096u, sector_align_);
        const uint64_t aligned_off = d.file_off & ~(static_cast<uint64_t>(align) - 1u);
        const size_t head_pad = static_cast<size_t>(d.file_off - aligned_off);
        const size_t read_len = ((head_pad + d.body_bytes + align - 1u) / align) * align;
        const size_t dn_split = (d.dn_off > 0 && d.dn_off < d.body_bytes) ? (head_pad + d.dn_off) : 0;
        auto req = strata::core::StreamExpertReq::make_contiguous_split(
            key, layer, gen, -1, nullptr, 0, aligned_off, read_len, dn_split, align);
        sched_.enqueue_prefetch(std::move(req));
    }

    /// Insert an expert copied back from VRAM (full-duplex D2H copyback) directly into an unpinned slot!
    bool insert_from_copyback(int key, const uint8_t* src, size_t bytes) {
        if (one_) return one_->insert_from_copyback(key, src, bytes);
        if (!open_ || !src || bytes == 0 || key < 0 || static_cast<size_t>(key) >= descs_.size()) return false;
        std::lock_guard<std::mutex> lk(mu_);
        if (where_.find(key) != where_.end()) return true;
        const int slot = evict_lru_locked();
        if (slot < 0) return false;
        auto& sl = slots_[static_cast<size_t>(slot)];
        if (sl.key >= 0) where_.erase(sl.key);
        sl.key = key;
        sl.tick = ++tick_;
        sl.pin = 0;
        sl.head_pad = 0;
        sl.prefetch = false;
        where_[key] = slot;
        std::memcpy(pool_ + static_cast<size_t>(slot) * slot_stride_, src, std::min(bytes, slot_stride_));
        if (auto* st = sched_.slot_state(slot)) st->mark_all_ready(key);
        return true;
    }

    void drop_stale(int layer, uint64_t gen) {
        if (one_) { one_->drop_stale(layer, gen); return; }
        if (open_) sched_.drop_stale(layer, gen);
    }

    /// Start background 500 ms quiet-time pre-population in priority order (`preload_keys`).
    void start_idle_preloader(std::vector<int> preload_keys, int idle_ms = 500) {
        if (!open_ || preload_keys.empty()) return;
        if (one_) { one_->start_idle_preloader(std::move(preload_keys), idle_ms); return; }
        idle_keys_ = std::move(preload_keys);
        idle_cursor_.store(0, std::memory_order_relaxed);
        idle_.start([this](const std::atomic<bool>& should_yield) -> bool {
            if (should_yield.load(std::memory_order_acquire)) return false;
            const size_t idx = idle_cursor_.fetch_add(1, std::memory_order_relaxed);
            if (idx >= idle_keys_.size()) return false;
            // Only preload while free slots remain so we never evict active decode experts
            {
                std::lock_guard<std::mutex> lk(mu_);
                if (static_cast<int>(where_.size()) >= std::max(1, n_slots_ - 4)) return false;
            }
            const int key = idle_keys_[idx];
            prefetch_hint(key, 0, UINT64_MAX);  // high gen so not dropped by drop_stale
            return true;
        }, idle_ms);
    }

    void notify_active() noexcept { if (one_) one_->notify_active(); else idle_.notify_active(); }
    void notify_idle()   noexcept { if (one_) one_->notify_idle(); else idle_.notify_idle(); }

    uint64_t hits()   const noexcept { return one_ ? one_->hits() : hits_.load(std::memory_order_relaxed); }
    uint64_t misses() const noexcept { return one_ ? one_->misses() : misses_.load(std::memory_order_relaxed); }
    uint64_t one_evictions() const noexcept { return one_ ? one_->evictions() : 0; }   // (U10b: the core store counts; the parent path: 0)
    uint64_t one_cancelled() const noexcept { return one_ ? one_->cancelled() : 0; }
    uint64_t one_fails() const noexcept { return one_ ? one_->fails() : 0; }
    strata::core::SsdSchedulerStats scheduler_stats() const { return one_ ? strata::core::SsdSchedulerStats{} : sched_.stats(); }

private:
    struct Slot {
        int      key       = -1;
        uint64_t tick      = 0;
        int      pin       = 0;
        int      io_active = 0;
        size_t   head_pad  = 0;
        bool     prefetch  = false;
    };

    /// U10b2: the slot is bound to a read that has failed or has been cancelled and that has not yet finished (io_active > 0, so the completion
    /// hook has still to remove the binding). mu_ held.
    bool read_failed_locked(int slot) const {
        if (slots_[static_cast<size_t>(slot)].io_active <= 0) return false;
        const auto* st = sched_.slot_state(slot);
        if (st == nullptr) return false;
        if (st->cancelled.load(std::memory_order_acquire)) return true;
        for (int p = 0; p < 3; ++p)
            if (st->proj_ready[p].load(std::memory_order_acquire) == strata::core::kProjError) return true;
        return false;
    }

    int evict_lru_locked() {
        int best = -1;
        uint64_t best_tick = ~0ull;
        for (int s = 0; s < n_slots_; ++s) {
            if (slots_[static_cast<size_t>(s)].pin > 0 || slots_[static_cast<size_t>(s)].io_active > 0) continue;
            if (slots_[static_cast<size_t>(s)].key < 0) return s;  // free slot immediately!
            if (slots_[static_cast<size_t>(s)].tick < best_tick) {
                best_tick = slots_[static_cast<size_t>(s)].tick;
                best = s;
            }
        }
        return best;
    }

    bool bind_prefetch_slot(int64_t key64, int& out_slot, uint8_t*& out_dst) {
        const int key = static_cast<int>(key64);
        if (key < 0 || static_cast<size_t>(key) >= descs_.size()) return false;
        const auto& d = descs_[static_cast<size_t>(key)];
        const size_t align = std::max<size_t>(4096u, sector_align_);
        const uint64_t aligned_off = d.file_off & ~(static_cast<uint64_t>(align) - 1u);
        const size_t head_pad = static_cast<size_t>(d.file_off - aligned_off);

        std::lock_guard<std::mutex> lk(mu_);
        if (where_.find(key) != where_.end()) return false;  // already present
        // Cap concurrent speculative in-flight slots to <= n_slots_/4 so demand always has free headroom!
        int io_busy = 0;
        for (int s = 0; s < n_slots_; ++s) {
            if (slots_[static_cast<size_t>(s)].io_active > 0) ++io_busy;
        }
        if (io_busy >= std::max(4, n_slots_ / 4)) return false;
        const int slot = evict_lru_locked();
        if (slot < 0) return false;
        auto& sl = slots_[static_cast<size_t>(slot)];
        if (sl.key >= 0) where_.erase(sl.key);
        sl.key = key;
        sl.tick = ++tick_;
        sl.pin = 0;  // speculative prefetches stay unpinned; io_active prevents eviction while reading!
        sl.io_active++;
        sl.head_pad = head_pad;
        sl.prefetch = true;
        if (auto* st = sched_.slot_state(slot)) st->reset_for_load(key);
        where_[key] = slot;
        out_slot = slot;
        out_dst  = pool_ + static_cast<size_t>(slot) * slot_stride_;
        return true;
    }

    bool read_raw(uint64_t off, uint8_t* dst, size_t len) const {
        size_t got = 0;
#ifdef _WIN32
        HANDLE ev = CreateEventA(nullptr, TRUE, FALSE, nullptr);
        bool ok = true;
        while (got < len) {
            OVERLAPPED ov{};
            const uint64_t cur = off + got;
            ov.Offset = static_cast<DWORD>(cur & 0xFFFFFFFFu);
            ov.OffsetHigh = static_cast<DWORD>(cur >> 32);
            ov.hEvent = ev;
            if (ev) ResetEvent(ev);
            const DWORD chunk = static_cast<DWORD>(std::min<size_t>(len - got, 1u << 30));
            DWORD n = 0;
            if (!ReadFile(h_, dst + got, chunk, &n, &ov)) {
                const DWORD le = GetLastError();
                if (le == ERROR_IO_PENDING) {
                    if (!GetOverlappedResult(h_, &ov, &n, TRUE)) {
                        if (GetLastError() == ERROR_HANDLE_EOF) break;
                        ok = false;
                        break;
                    }
                } else if (le == ERROR_HANDLE_EOF) {
                    break;
                } else {
                    ok = false;
                    break;
                }
            }
            if (n == 0) break;
            got += static_cast<size_t>(n);
        }
        if (ev) CloseHandle(ev);
        if (ok && got < len) std::memset(dst + got, 0, len - got);
        return ok;
#else
        while (got < len) {
            const ssize_t n = ::pread(fd_, dst + got, len - got, static_cast<off_t>(off + got));
            if (n < 0) {
                if (errno == EINTR) continue;
                return false;
            }
            if (n == 0) break;
            got += static_cast<size_t>(n);
        }
        if (got < len) std::memset(dst + got, 0, len - got);
        return true;
#endif
    }

    bool open_ = false;
    bool direct_ = false;
    size_t sector_align_ = 4096;
    size_t slot_stride_ = 0;
    size_t pool_bytes_ = 0;
    int n_slots_ = 0;
    uint8_t* pool_ = nullptr;
    bool custom_alloc_ = false;
    AllocFn alloc_fn_;
    FreeFn  free_fn_;

#ifdef _WIN32
    HANDLE h_ = INVALID_HANDLE_VALUE;
#else
    int fd_ = -1;
#endif

    std::vector<InkColdExpertDesc> descs_;
    std::mutex mu_;
    std::vector<Slot> slots_;
    std::unordered_map<int, int> where_;
    uint64_t tick_ = 0;
    strata::core::TwoPriorityExpertScheduler sched_;
    strata::core::IdlePreloader idle_;
    std::vector<int> idle_keys_;
    std::atomic<size_t> idle_cursor_{0};
    std::atomic<uint64_t> hits_{0};
    std::atomic<uint64_t> misses_{0};
    std::unique_ptr<InkOneStore> one_;   // U10b: set when STRATA_ONE_STORE carries the experts; null = the parent body above
};

}  // namespace ink2
