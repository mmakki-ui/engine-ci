// core/one_vmm_pool.hpp - one/b1a (UB-T1): the elastic pool of the ONE ENGINE core. ASD-STE100. Header-only C++17, host code, no GPU call.
// Port of upstream 52954a6a0 (the elastic pool header: heat tracker class and pool class) in the final form of c4fb1f7af, with 993666eef
// (map_tail, unmap_tail), d5026839f (the KV grows in virtual memory), 24a663ca7, 40f752f75, 0fb8ce7ae (the arming rules: adapter side, see one_kv.hpp).
// The interface is the frozen one of SCOPE-B-LEVER-MAP.md section 3.
//
// What the pool does: one strata::core::VmmRange whose base never moves holds the experts in pack order (hottest first). The KV takes whole 2 MiB
// chunks from the cold tail of the range, so the KV stays on the card and no chunk is released to the driver. An expert that leaves the card is
// copied to the host first (the publish callback of reclaim_chunks).
//
// Differences from upstream (each is a rule of the one engine):
//   - No model name, no model constant. The loop multiplicity, the first and last looped layer, the typical pick rate and the picks of one token are
//     DATA that the adapter gives in HeatLayout. The upstream values for a model with a looped core are 3, 6..18, 0.0625, 8 * 48; they are not in this file.
//   - No getenv. The switch rows are in one_place.hpp (STRATA_ONE_PLACE_POOL, STRATA_ONE_PLACE_POOL_MIN_MIB, one_pool_start); the pool gets the
//     floor as a number (Config). A bad switch value exits 2 there (the one fault rule); upstream ignored a bad floor.
//   - The one-slot rule is one_pool_slots_ok (one_place.hpp), not a member of the pool.
//   - The map from key to slot is written through a bounds check (upstream wrote key_to_slot_[key] after a swap without one).
// Callers (named, rule "a core body with one model caller is not done"): the adapter of the looped-core model (unit B1b) and the adapter of the
// second model (unit B1c). On this branch both adapters are not wired yet: see REPORT.md of B1a.
#ifndef STRATA_ONE_VMM_POOL_HPP
#define STRATA_ONE_VMM_POOL_HPP

#include "strata/core/vmm.hpp"
#include "one_place.hpp"   // U-ADAPT-CORE-2: one_row (pair.heat.* rows)

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace strata::one {

// The data of the adapter. loop_mult: how often a layer of the looped core [core_start, core_end) runs for one token (1 = no loop).
// prior_pick_rate: the typical picks of one expert for one visit before anything is seen. picks_per_token: the picks of all layers for one token.
struct HeatLayout {
    int   n_phys          = 0;
    int   n_experts       = 0;
    int   core_start      = 0;
    int   core_end        = 0;
    float loop_mult       = 1.0f;
    float prior_pick_rate = 0.0f;
    double picks_per_token = 0.0;
    // U-ADAPT-CORE-2: heat parameters come from pair.heat.* rows (0 if unset); decay per token is derived as 2^(-1 / half_life_tokens).
    float half_life_tokens = static_cast<float>(one_row("pair.heat.half_life_tokens"));
    float conf_tokens      = static_cast<float>(one_row("pair.heat.conf_tokens"));
};

// Routing heat with half-life and confidence horizon from HeatLayout (pair.heat.*). A prefill chunk (batch_m >= 16) changes nothing.
class ExpertHeat {
public:
    static float decay_from_half_life(float half_life) noexcept {
        return (half_life > 0.0f) ? std::pow(0.5f, 1.0f / half_life) : 0.0f;
    }

    // vram_order: the keys in pack order (empty: every prior is 0.5). optional_prior: one value for each key (replaces the order).
    void init(const HeatLayout& layout, const std::vector<uint16_t>& vram_order, const float* optional_prior = nullptr) {
        lay_ = layout;
        decay_per_token_ = decay_from_half_life(lay_.half_life_tokens);
        const int total = layout.n_phys * layout.n_experts;
        prior_.assign(static_cast<size_t>(std::max(0, total)), 0.5f);
        recent_.assign(static_cast<size_t>(std::max(0, total)), 0.0f);
        tokens_seen_ = 0.0f;
        if (optional_prior) {
            for (int k = 0; k < total; ++k) prior_[static_cast<size_t>(k)] = std::max(1e-4f, optional_prior[k]);
        } else if (static_cast<int>(vram_order.size()) == total) {
            for (int rank = 0; rank < total; ++rank) {
                const uint16_t key = vram_order[static_cast<size_t>(rank)];
                if (key < static_cast<uint16_t>(total)) {
                    const float frac = static_cast<float>(rank) / static_cast<float>(std::max(1, total - 1));
                    prior_[key] = 1.0f - 0.65f * frac;
                }
            }
        }
    }

    float loop_weight(int il) const noexcept { return (il >= lay_.core_start && il < lay_.core_end) ? lay_.loop_mult : 1.0f; }

    // recent_ = picks per token (a looped layer counts once per visit, so the loop is in it). Fed by record_step (host) or by set_recent (the card's counts).
    void record_step(const int32_t* routed_keys, int count, int batch_m) noexcept {
        if (batch_m >= 16 || recent_.empty()) return;
        const float g = decay_per_token_;
        const float decay = (batch_m <= 1) ? g : std::pow(g, static_cast<float>(std::min(batch_m, 8)));
        for (float& r : recent_) r *= decay;
        const float bump = 1.0f - g;
        for (int i = 0; i < count; ++i) {
            const int k = routed_keys[i];
            if (k >= 0 && static_cast<size_t>(k) < recent_.size()) recent_[static_cast<size_t>(k)] += bump;
        }
        tokens_seen_ += static_cast<float>(std::max(1, batch_m));
    }
    // counts[i] = the decayed pick count of key i. The tokens behind it are read off the total (picks_per_token / (1 - gamma) is a full history).
    void set_recent(const float* counts, int n) noexcept {
        if (recent_.empty()) return;
        const float g = decay_per_token_;
        double mass = 0.0;
        for (int i = 0; i < n && static_cast<size_t>(i) < recent_.size(); ++i) {
            recent_[static_cast<size_t>(i)] = counts[i] * (1.0f - g);
            mass += counts[i];
        }
        if (!(g > 0.0f && g < 1.0f)) { tokens_seen_ = 0.0f; return; }
        const double full = lay_.picks_per_token / (1.0 - static_cast<double>(g));
        if (!(full > 0.0)) { tokens_seen_ = 0.0f; return; }
        const double fill = std::min(0.999, mass / full);
        tokens_seen_ = static_cast<float>(std::log(1.0 - fill) / std::log(static_cast<double>(g)));
    }
    float tokens_seen() const noexcept { return tokens_seen_; }

    // Residency score = the cold hits per token that keeping the expert saves. At first it is the prior, with conf_tokens of history the measured rate.
    float score(int key) const noexcept {
        if (key < 0 || static_cast<size_t>(key) >= prior_.size()) return 0.0f;
        const int il = lay_.n_experts > 0 ? (key / lay_.n_experts) : 0;
        const float conf = (lay_.conf_tokens > 0.0f) ? std::min(1.0f, tokens_seen_ / lay_.conf_tokens) : 0.0f;
        const float prior_rate = loop_weight(il) * lay_.prior_pick_rate * prior_[static_cast<size_t>(key)];
        return (1.0f - conf) * prior_rate + conf * recent_[static_cast<size_t>(key)];
    }

    // The pack order score: (loop multiplicity x prior) / body bytes. The adapter sorts its slots by it (descending).
    float static_density_score(int key, uint32_t body_bytes) const noexcept {
        const float b = static_cast<float>(std::max<uint32_t>(1u, body_bytes));
        if (key < 0 || static_cast<size_t>(key) >= prior_.size()) return 0.0f;
        const int il = lay_.n_experts > 0 ? (key / lay_.n_experts) : 0;
        return (loop_weight(il) * prior_[static_cast<size_t>(key)]) / b;
    }

private:
    HeatLayout lay_{};
    float decay_per_token_ = decay_from_half_life(lay_.half_life_tokens);
    std::vector<float> prior_;
    std::vector<float> recent_;
    float tokens_seen_ = 0.0f;
};

// One expert slot of the pool. gu_code and dn_code are the quant codes: a swap is allowed only between slots with equal bytes and equal codes.
struct PoolSlot {
    int      key        = -1;     // layer * n_experts + expert
    uint64_t body_off   = 0;      // byte offset in the range [0, total_bytes)
    uint32_t body_bytes = 0;
    uint8_t  gu_code    = 0;
    uint8_t  dn_code    = 0;
    bool     resident   = false;  // true: on the card; false: on the host
};

// The numbers of one pool. min_keep_bytes comes from one_pool_start (one_place.hpp); it is the floor of the mapped part.
struct PoolConfig {
    uint64_t min_keep_bytes = 0;
    int max_swaps_per_reclaim = static_cast<int>(one_row("pair.heat.max_swaps_per_reclaim"));
};

class VmmPool {
public:
    VmmPool() = default;
    ~VmmPool() { release(); }
    VmmPool(const VmmPool&) = delete;
    VmmPool& operator=(const VmmPool&) = delete;

    bool active() const noexcept { return active_; }
    uint8_t* base() const noexcept { return vmm_.base(); }
    uint64_t granularity() const noexcept { return gran_; }
    int64_t total_chunks() const noexcept { return vmm_.chunks(); }
    int64_t mapped_chunks() const noexcept { return mapped_hi_; }
    uint64_t mapped_bytes() const noexcept { return static_cast<uint64_t>(mapped_hi_) * gran_; }
    uint64_t total_bytes() const noexcept { return total_bytes_; }
    int64_t floor_chunks() const noexcept { return gran_ == 0 ? 0 : static_cast<int64_t>((min_keep_bytes_ + gran_ - 1) / gran_); }   // the mapped part never goes below these chunks (FIX-INK-POOL17 item 2)
    size_t resident_count() const noexcept { return n_resident_; }

    // A full first mapping alone can still donate its tail to KV.
    bool all_resident_fixed() const noexcept {
        return active() && !slots_.empty() && resident_count() == slots_.size() &&
               mapped_chunks() == total_chunks() && floor_chunks() == total_chunks();
    }

    uint64_t reclaimable_bytes() const noexcept {
        if (!active_) return 0;
        const uint64_t cur = mapped_bytes();
        return cur > min_keep_bytes_ ? (cur - min_keep_bytes_) : 0ull;
    }

    ExpertHeat& heat() noexcept { return heat_; }
    const ExpertHeat& heat() const noexcept { return heat_; }
    const std::vector<PoolSlot>& slots() const noexcept { return slots_; }

    // false: no virtual memory, no bytes, no room, or the first mapping failed. Nothing stays held on false.
    bool init_vmm(uint64_t total_bytes, uint64_t init_vram_bytes, const std::vector<PoolSlot>& ordered_slots, const PoolConfig& cfg) {
        release_pool();
        if (!strata::core::vmm_available() || total_bytes == 0) return false;
        gran_ = strata::core::vmm_granularity();
        if (gran_ == 0) return false;
        if (!vmm_.reserve(total_bytes)) return false;

        total_bytes_           = total_bytes;
        min_keep_bytes_        = std::min(total_bytes, cfg.min_keep_bytes);
        max_swaps_per_reclaim_ = std::max(0, cfg.max_swaps_per_reclaim);
        slots_          = ordered_slots;
        key_to_slot_.assign(slots_.size(), -1);
        for (size_t i = 0; i < slots_.size(); ++i) set_map(slots_[i].key, static_cast<int>(i));

        const uint64_t clamped_init = std::min(total_bytes, init_vram_bytes);
        const int64_t want_chunks = static_cast<int64_t>((clamped_init + gran_ - 1) / gran_);
        if (want_chunks > 0 && !vmm_.map_range(0, want_chunks, [this] { return take_donated_chunk(); })) {
            release_pool();   /* SW2 (B1a minor 2): the host vectors go too */
            return false;
        }
        mapped_hi_ = want_chunks;
        active_    = true;
        refresh_residency_counts();
        return true;
    }

    // Frees the chunks and the address range. release() is the same (for a caller that means "all of it").
    void release_pool() {
        for (strata::core::VmmChunk h : donor_chunks_) strata::core::vmm_chunk_free(h);
        donor_chunks_.clear();
        vmm_.release();
        slots_.clear();
        key_to_slot_.clear();
        mapped_hi_             = 0;
        total_bytes_           = 0;
        max_swaps_per_reclaim_ = 0;
        n_resident_  = 0;
        active_      = false;
    }
    void release() { release_pool(); }

    void donate_chunk(strata::core::VmmChunk h) {
        if (h != 0) donor_chunks_.push_back(h);
    }
    strata::core::VmmChunk take_donated_chunk() {
        if (donor_chunks_.empty()) return 0;
        const strata::core::VmmChunk h = donor_chunks_.back();
        donor_chunks_.pop_back();
        return h;
    }
    size_t donated_chunk_count() const noexcept { return donor_chunks_.size(); }

    // For a pool whose contents the caller manages (a slot pool with no expert table): the mapped part is a prefix of the range; these two move
    // its end. unmap_tail gives the top `take` mapped chunks (never below min_keep_bytes) to the donor list, or back to the OS. Returns how many.
    int64_t unmap_tail(int64_t take, bool release_to_os) {
        if (!active_ || take <= 0) return 0;
        const int64_t min_chunks = static_cast<int64_t>((min_keep_bytes_ + gran_ - 1) / gran_);
        take = std::min(take, mapped_hi_ > min_chunks ? mapped_hi_ - min_chunks : 0);
        int64_t n = 0;
        for (int64_t c = mapped_hi_ - 1; n < take; --c, ++n) {
            const strata::core::VmmChunk h = vmm_.unmap(c);
            if (h != 0) {
                if (release_to_os) strata::core::vmm_chunk_free(h);
                else donor_chunks_.push_back(h);
            }
        }
        mapped_hi_ -= n;
        return n;
    }
    // Maps up to `add` chunks behind the mapped prefix: donated chunks first, new ones from the OS only when allowed. Returns how many.
    int64_t map_tail(int64_t add, bool allow_os_alloc) {
        if (!active_ || add <= 0 || mapped_hi_ >= vmm_.chunks()) return 0;
        add = std::min(add, vmm_.chunks() - mapped_hi_);
        if (!allow_os_alloc) add = std::min<int64_t>(add, static_cast<int64_t>(donor_chunks_.size()));
        int64_t n = 0;
        while (n < add && vmm_.map_range(mapped_hi_, mapped_hi_ + 1, [this] { return take_donated_chunk(); })) { ++mapped_hi_; ++n; }
        return n;
    }

    // Takes `need_chunks` from the tail for the KV (never below the floor). Order of the calls:
    //   sync_fn()                              the card is idle
    //   d2d_swap_fn(hot_off, cold_off, bytes)  a hot expert of the tail swaps with a colder one below the cut; true = done
    //   publish_fn(evicted_keys, moved_keys)   the adapter copies each evicted expert to the host and updates its table (the copy is made HERE, before the unmap)
    //   sync_fn()                              then the chunks are unmapped into the donor list (or to the OS)
    template <class SyncFn, class D2DSwapFn, class PublishFn>
    int64_t reclaim_chunks(int64_t need_chunks, bool release_to_os, SyncFn&& sync_fn, D2DSwapFn&& d2d_swap_fn, PublishFn&& publish_fn) {
        if (!active_ || need_chunks <= 0) return 0;
        const int64_t min_chunks = static_cast<int64_t>((min_keep_bytes_ + gran_ - 1) / gran_);
        const int64_t avail = mapped_hi_ > min_chunks ? (mapped_hi_ - min_chunks) : 0;
        const int64_t take  = std::min(need_chunks, avail);
        if (take <= 0) return 0;

        sync_fn();

        const int64_t new_hi   = mapped_hi_ - take;
        const uint64_t cut_off = static_cast<uint64_t>(new_hi) * gran_;

        std::vector<size_t> victims;
        for (size_t i = 0; i < slots_.size(); ++i) {
            if (slots_[i].resident && slots_[i].body_off + slots_[i].body_bytes > cut_off) victims.push_back(i);
        }
        std::sort(victims.begin(), victims.end(), [&](size_t a, size_t b) { return heat_.score(slots_[a].key) > heat_.score(slots_[b].key); });

        std::vector<std::pair<int, uint64_t>> moved_keys;
        int swaps_done = 0;

        for (size_t vi : victims) {
            if (swaps_done >= max_swaps_per_reclaim_) break;
            const float v_score = heat_.score(slots_[vi].key);
            ptrdiff_t best_ci = -1;
            float best_c_score = v_score * 0.90f;   // a swap needs a partner at least 10 % colder
            for (ptrdiff_t ci = static_cast<ptrdiff_t>(slots_.size()) - 1; ci >= 0; --ci) {
                const auto& cand = slots_[static_cast<size_t>(ci)];
                if (!cand.resident || cand.body_off + cand.body_bytes > cut_off) continue;
                if (cand.body_bytes != slots_[vi].body_bytes || cand.gu_code != slots_[vi].gu_code || cand.dn_code != slots_[vi].dn_code) continue;
                const float cs = heat_.score(cand.key);
                if (cs < best_c_score) {
                    best_c_score = cs;
                    best_ci = ci;
                    if (best_c_score <= 0.01f) break;
                }
            }
            if (best_ci >= 0) {
                auto& hot_s  = slots_[vi];
                auto& cold_s = slots_[static_cast<size_t>(best_ci)];
                if (d2d_swap_fn(hot_s.body_off, cold_s.body_off, hot_s.body_bytes)) {
                    std::swap(hot_s.key, cold_s.key);
                    set_map(hot_s.key, static_cast<int>(vi));
                    set_map(cold_s.key, static_cast<int>(best_ci));
                    moved_keys.emplace_back(hot_s.key, hot_s.body_off);
                    moved_keys.emplace_back(cold_s.key, cold_s.body_off);
                    ++swaps_done;
                }
            }
        }

        std::vector<int> evicted_keys;
        evicted_keys.reserve(victims.size());
        for (auto& s : slots_) {
            if (s.resident && s.body_off + s.body_bytes > cut_off) {
                s.resident = false;
                --n_resident_;
                evicted_keys.push_back(s.key);
            }
        }

        publish_fn(evicted_keys, moved_keys);
        sync_fn();

        int64_t unmapped = 0;
        for (int64_t c = mapped_hi_ - 1; c >= new_hi; --c) {
            const strata::core::VmmChunk h = vmm_.unmap(c);
            if (h != 0) {
                if (release_to_os) strata::core::vmm_chunk_free(h);
                else donor_chunks_.push_back(h);
                ++unmapped;
            }
        }
        mapped_hi_ = new_hi;
        return unmapped;
    }

    // The KV gave chunks back (a context ended): they map behind the experts that left, and those are read back from the host
    // (h2d_reload_fn(key, dst_off, bytes): true = done).
    template <class H2DReloadFn, class SyncFn, class RestorePublishFn>
    int64_t regrow_chunks(int64_t add_chunks, bool allow_os_alloc, H2DReloadFn&& h2d_reload_fn, SyncFn&& sync_fn, RestorePublishFn&& restore_publish_fn) {
        if (!active_ || add_chunks <= 0 || mapped_hi_ >= vmm_.chunks()) return 0;
        const int64_t max_add = vmm_.chunks() - mapped_hi_;
        int64_t target_add = std::min(add_chunks, max_add);
        if (!allow_os_alloc) target_add = std::min<int64_t>(target_add, static_cast<int64_t>(donor_chunks_.size()));
        if (target_add <= 0) return 0;

        const int64_t old_hi = mapped_hi_;
        int64_t cur_hi = old_hi;
        while (cur_hi < old_hi + target_add) {
            if (!vmm_.map_range(cur_hi, cur_hi + 1, [this] { return take_donated_chunk(); })) break;
            ++cur_hi;
        }
        if (cur_hi == old_hi) return 0;
        mapped_hi_ = cur_hi;

        const uint64_t new_cap_bytes = mapped_bytes();
        std::vector<std::pair<int, uint64_t>> restored;
        for (auto& s : slots_) {
            if (!s.resident && s.body_off + s.body_bytes <= new_cap_bytes) {
                if (h2d_reload_fn(s.key, s.body_off, s.body_bytes)) {
                    s.resident = true;
                    ++n_resident_;
                    restored.emplace_back(s.key, s.body_off);
                }
            }
        }
        sync_fn();
        if (!restored.empty()) {
            restore_publish_fn(restored);
            sync_fn();
        }
        return cur_hi - old_hi;
    }

private:
    void set_map(int key, int idx) noexcept {
        if (key >= 0 && static_cast<size_t>(key) < key_to_slot_.size()) key_to_slot_[static_cast<size_t>(key)] = idx;
    }
    void refresh_residency_counts() noexcept {
        const uint64_t cap = mapped_bytes();
        n_resident_ = 0;
        for (auto& s : slots_) {
            s.resident = (s.body_off + s.body_bytes <= cap);
            if (s.resident) ++n_resident_;
        }
    }

    strata::core::VmmRange vmm_;
    std::vector<strata::core::VmmChunk> donor_chunks_;
    std::vector<PoolSlot> slots_;
    std::vector<int> key_to_slot_;
    ExpertHeat heat_;
    uint64_t gran_           = 0;
    uint64_t total_bytes_           = 0;
    uint64_t min_keep_bytes_        = 0;
    int      max_swaps_per_reclaim_ = 0;
    int64_t  mapped_hi_      = 0;
    size_t   n_resident_     = 0;
    bool     active_         = false;
};

}  // namespace strata::one

#endif  // STRATA_ONE_VMM_POOL_HPP
