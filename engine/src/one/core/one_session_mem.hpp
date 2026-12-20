// core/one_session_mem.hpp - one/core: the SESSION MEMORY of the ONE ENGINE (step E2, unit MEM, 10 Dec 2026). ASD-STE100. Host code, C++17, no CUDA type, no model name.
// Design: desk/qwen4/plan/e1/ONE-PAGE-CORE-DESIGN.md section 2 (part MEMORY) and decision D5: the core owns the ROOM, the ADMIT and the PAGED BLOCK TABLE;
// the family owns the BYTES of its state kinds (the rows of strata_family.spec) and the ONE commit (strata_family.commit, core/one_family.hpp).
//
// What this file holds:
//   1. SessionMem   the block table of the paged KV of each slot, with the prefix share (kept starts). LIFTED from qwen4/qwen4_kv_pool.hpp
//                   (class Qwen4KvPool: the lines 88-351 of commit bb3fd89; the unit text names 197-351, the lines 88-196 of the same class (init,
//                   the slots, ensure) are lifted with it, because the lines 197-351 call them). The body keeps its behaviour. What changed: (a) no TrunkDims and no model name: the bytes of one
//                   position for each KV format are DATA of the family (Cfg::pos_b); (b) the room is not a constant: set_room moves it;
//                   (c) the engine name of the records is a Cfg field. The model part of the old file (kv_layer_table, kv_idx_bytes_per_pos,
//                   kv_bytes_per_pos, kv_switches_start) is NOT lifted: it is the family math, and strata_kv_start of core/one_kv.hpp has the switch rule.
//   2. mem_grow, mem_shrink   the room. The room of the session is the mapped prefix of ONE VmmPool whose contents the caller manages (a pool with
//                   no expert table). The grow takes the rule strata_kv_pool_need_chunks (core/one_kv.hpp) and the calls VmmPool::map_tail and
//                   VmmPool::unmap_tail (core/one_vmm_pool.hpp). No second pool, no cudaMalloc page. The room is an ARGUMENT (avail, floor): the
//                   function reads no free memory (design section 2, rule 2).
//   3. mem_clamp_cells   the clamp of a grow to fewer cells on a grid (desk/qwen4/plan/e1/C8.md:68; the form of the Basalt kv_fit_side). One function.
//   4. mem_state_from_spec, mem_commit, MemImages   the calls to the family port: the spec rows give the bytes of the non-paged state of a slot and
//                   of its kept-start image; mem_commit is the ONE commit of a verify window; MemImages carries the kept-start image through
//                   family.save and family.restore (a family that declines, -1, keeps no image: the share is then off for it).
//
// Rules of the block table (unchanged from the lifted body):
//   - A block holds `align` positions of ALL paged layers of a slot (data: one_place_align_tokens). A block is NOT a whole number of 2 MiB chunks:
//     the room is a chunk prefix of one range, a block may cross a chunk edge, the count of blocks is floor(room / block bytes) (C8.md:55).
//   - The slot grows by whole blocks. A block that other owners share (reference count above 1) is never written: prepare_write gives the writer a
//     private copy first (copy-on-write; the copy itself is a device call of the family, the callback CopyBlock).
//   - A kept start is the first k blocks of a slot, shared by reference count. strata_pfx_find and strata_pfx_victim (core/one_prefix.hpp) decide.
//   - A family whose KV is paged lists its paged kind with bytes_slot 0 in its spec rows: the block table holds those bytes (see mem_state_from_spec).
#ifndef STRATA_ONE_SESSION_MEM_HPP
#define STRATA_ONE_SESSION_MEM_HPP

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "one_family.hpp"      // strata_family, strata_fam_state, the rollback methods
#include "one_kv.hpp"          // strata_kv_trigger, strata_kv_pool_need_chunks, strata_kv_pool_free_room
#include "one_prefix.hpp"      // strata_pfx_ent, strata_pfx_find, strata_pfx_victim, strata_pfx_rec
#include "one_vmm_pool.hpp"    // strata::one::VmmPool (map_tail, unmap_tail)

namespace strata::one {

// The KV formats of the core switch STRATA_ONE_KV_FMT are the numbers 0 .. 3 (strata_kv_fmt in core/one_kv.hpp).
constexpr int kMemFmts = 4;

// ---- 1. the block table (lifted) -------------------------------------------------------------------------------------------------------------------
class SessionMem {
public:
    struct Cfg {
        int align = 0;                  // positions of one block: one_place_align_tokens (1..65536)
        int64_t pos_b[kMemFmts] = {0, 0, 0, 0};   // the bytes of ONE position (all paged layers, K and V and the indexer) for each KV format: DATA of the family
        int max_slots = 0;
        int64_t room_b = 0;             // the card bytes that the pool may use; the pool never allocates over it. mem_grow and mem_shrink move it (set_room)
        int fmt = 0;                    // the KV format of a slot that passes the threshold (0..3)
        int dev_fmt = -1;               // the format of the device pool: one pool, one format. >= 0: open_slot refuses a slot whose format (by max_ctx) differs. -1: no check
        long long min_ctx = 0;          // pair.kv_fmt_min_ctx: a slot of max_ctx >= min_ctx uses fmt (strata_kv_trigger)
        bool prefix_on = false;
        size_t pfx_floor = 0, pfx_tail = 0;   // strata_pfx_find: the least kept tokens above floor, the tokens that the prompt keeps for itself (tail)
        size_t pfx_keep_max = 0;        // strata_pfx_victim: the most kept starts (0 = no start is kept)
        unsigned long long pfx_budget_b = 0;   // strata_pfx_victim: the most bytes of the kept starts (the bytes of all blocks of each start)
        const char* engine = "?";       // the name in the [one-pfx] records (data of the build)
        uint64_t state_slot_b = 0;      // the bytes of the non-paged state of one slot (mem_state_from_spec); the block table does not count them
        // The state that is NOT paged (the indexer, a recurrent state, a history ring) is in the kept-start image: on_keep(entry, slot, n) makes the image
        // of the first n positions of the slot, on_adopt(entry, slot, n) puts it into the adopting slot, on_evict(entry) frees it. MemImages makes these
        // three from the family port. Empty callbacks (a desk test): nothing is copied. A callback that returns false makes keep / adopt do nothing.
        std::function<bool(int entry, int slot, int64_t n)> on_keep, on_adopt;
        std::function<void(int entry)> on_evict;
        bool experts_fixed = false;    // the expert pool holds every body and KV cannot reclaim any of its chunks
    };
    // The device copy of one block (all layers): src block id -> dst block id. May be empty in a test that has no device.
    using CopyBlock = std::function<bool(int src, int dst)>;

    bool init(const Cfg& c, std::string* why) {
        c_ = c;
        if (c.align < 1 || c.align > 65536) return fail(why, "the block size (pair.kv.align_tokens) is not in 1 .. 65536");
        if (c.max_slots < 1) return fail(why, "max_slots is not positive");
        if (c.fmt < 0 || c.fmt >= kMemFmts) return fail(why, "the KV format is not in 0 .. 3");
        if (c.room_b < 1) return fail(why, "the pool room is not positive");
        if (c.dev_fmt < -1 || c.dev_fmt >= kMemFmts) return fail(why, "the device KV format is not in -1 .. 3");
        // A slot has format 0 or c.fmt (open_slot): only these two are sized. The other values copy format 0 (they are never used).
        for (int f = 0; f < kMemFmts; ++f) {
            const bool used = f == 0 || f == c.fmt;
            const int64_t pos_b = c.pos_b[used ? f : 0];
            if (pos_b < 1) return fail(why, "the bytes of one position of the KV format " + std::to_string(f) + " are not positive (the family gives no paged layer)");
            fmt_block_b_[f] = pos_b * c.align;
        }
        slots_.assign((size_t) c.max_slots, Slot());
        used_b_ = 0;
        blocks_.clear(); free_ids_.clear(); kept_.clear();
        clock_ = 0; next_entry_ = 0;
        adopted_ = 0; cow_copies_ = 0;
        return true;
    }
    const Cfg& cfg() const { return c_; }
    int64_t block_bytes(int fmt) const { return fmt_block_b_[fmt < 0 || fmt >= kMemFmts ? 0 : fmt]; }
    int64_t pos_bytes(int fmt) const { return block_bytes(fmt) / c_.align; }
    int64_t used_bytes() const { return used_b_; }
    int64_t free_bytes() const { return c_.room_b - used_b_; }
    int64_t room_bytes() const { return c_.room_b; }
    int blocks_in_use() const { int n = 0; for (const Block& b : blocks_) n += b.ref > 0 ? 1 : 0; return n; }
    int ref(int block) const { return block >= 0 && block < (int) blocks_.size() ? blocks_[(size_t) block].ref : -1; }
    // The block table is as large as the highest block id + 1: the device pool needs that many pages.
    int block_id_span() const { return (int) blocks_.size(); }

    // ---- the room -----------------------------------------------------------------------------------------------------------------------------
    // The room that the table cannot give up: the bytes of the blocks in use, and the pages of the highest block id in use (a block id is a page
    // of the device range; a page above the room has no memory). Conservative: the largest block of the formats that the table sizes.
    int64_t min_room_bytes() const {
        int64_t top = 0;
        for (size_t i = blocks_.size(); i > 0; --i) if (blocks_[i - 1].ref > 0) { top = (int64_t) i; break; }
        int64_t unit = c_.dev_fmt >= 0 ? fmt_block_b_[c_.dev_fmt] : 0;
        if (c_.dev_fmt < 0) for (int f = 0; f < kMemFmts; ++f) unit = std::max(unit, fmt_block_b_[f]);
        return std::max(used_b_, top * unit);
    }
    // Sets the room (the mapped prefix of the pool changed). false (nothing changed): the new room is below min_room_bytes().
    bool set_room(int64_t room_b) {
        if (room_b < min_room_bytes()) return false;
        c_.room_b = room_b;
        return true;
    }

    // ---- the slots --------------------------------------------------------------------------------------------------------------------------------
    // max_ctx: the highest context this slot may reach (the format rule strata_kv_trigger decides once, at open).
    bool open_slot(int slot, int64_t max_ctx, std::string* why) {
        Slot* s = at(slot, why);
        if (s == nullptr) return false;
        if (s->open) return fail(why, "slot " + std::to_string(slot) + " is open already");
        *s = Slot();
        s->open = true;
        s->fmt = strata_kv_trigger(c_.fmt, max_ctx - 1, c_.min_ctx) ? c_.fmt : 0;
        if (c_.dev_fmt >= 0 && s->fmt != c_.dev_fmt) {
            const int f = s->fmt;
            *s = Slot();
            return fail(why, "slot " + std::to_string(slot) + " at max_ctx " + std::to_string((long long) max_ctx) + " has KV format " + std::to_string(f) + " (pair.kv_fmt_min_ctx), the device pool has format " + std::to_string(c_.dev_fmt) + ": one pool, one format (the regime decides it, kv_regime_fmt)");
        }
        return true;
    }
    // The pool bytes that a slot of max_ctx tokens holds when all its blocks are taken (the blocks of max_ctx tokens, the format rule of open_slot). It reads the configuration only, so it is
    // safe to call while another thread steps the pool. -1 and `why`: open_slot would refuse the slot (one pool, one format).
    int64_t bytes_for(int64_t max_ctx, std::string* why) const {
        if (max_ctx < 1) { if (why) *why = "bytes_for: max_ctx is not positive"; return -1; }
        const int f = strata_kv_trigger(c_.fmt, max_ctx - 1, c_.min_ctx) ? c_.fmt : 0;
        if (c_.dev_fmt >= 0 && f != c_.dev_fmt) { if (why) *why = "a slot at max_ctx " + std::to_string((long long) max_ctx) + " has KV format " + std::to_string(f) + ", the device pool has format " + std::to_string(c_.dev_fmt) + ": one pool, one format"; return -1; }
        return ((max_ctx + c_.align - 1) / c_.align) * block_bytes(f);
    }
    // The room that the admit needs for a slot of max_ctx tokens: the paged bytes (bytes_for) and the non-paged state of the family (state_slot_b).
    int64_t slot_room_bytes(int64_t max_ctx, std::string* why) const {
        const int64_t kv = bytes_for(max_ctx, why);
        return kv < 0 ? -1 : kv + (int64_t) c_.state_slot_b;
    }
    // Net extra pool bytes a slot may require to reach max_ctx tokens (resetting its exclusive ref==1 blocks, or CoW of its shared ref>1 blocks inside max_ctx).
    int64_t slot_need_bytes(int slot, int64_t max_ctx, std::string* why) const {
        const int64_t need = bytes_for(max_ctx, why);
        if (need < 0) return -1;
        if (!is_open(slot)) return need;
        const Slot& s = slots_[(size_t) slot];
        const int64_t bb = block_bytes(s.fmt);
        const int64_t need_blocks = (max_ctx + c_.align - 1) / c_.align;
        int64_t priv_b = 0;
        int64_t shared_in_need_b = 0;
        for (size_t i = 0; i < s.blocks.size(); ++i) {
            const int r = blocks_[(size_t) s.blocks[i]].ref;
            if (r == 1) priv_b += bb;
            else if (r > 1 && (int64_t) i < need_blocks) shared_in_need_b += bb;
        }
        return std::max<int64_t>(std::max<int64_t>(0, need - priv_b), shared_in_need_b);
    }
    bool is_open(int slot) const { return slot >= 0 && slot < (int) slots_.size() && slots_[(size_t) slot].open; }
    int slot_fmt(int slot) const { return slots_[(size_t) slot].fmt; }
    void close_slot(int slot) {
        if (!is_open(slot)) return;
        Slot& s = slots_[(size_t) slot];
        for (int b : s.blocks) release(b);
        s = Slot();
    }
    int64_t len(int slot) const { return slots_[(size_t) slot].len; }
    int64_t capacity(int slot) const { return (int64_t) slots_[(size_t) slot].blocks.size() * c_.align; }
    const std::vector<int>& blocks(int slot) const { return slots_[(size_t) slot].blocks; }
    int64_t shared_tokens(int slot) const { return slots_[(size_t) slot].shared; }

    // The slot holds blocks for `tokens` positions. false (nothing changed): the pool room is short; `why` says how many bytes are missing. The caller then runs mem_grow
    // (or the plan of the admit) and asks again, or it refuses the request.
    bool ensure(int slot, int64_t tokens, std::string* why) {
        Slot* s = at_open(slot, why);
        if (s == nullptr) return false;
        const int64_t need = (tokens + c_.align - 1) / c_.align;
        const int64_t have = (int64_t) s->blocks.size();
        if (need <= have) return true;
        const int64_t add_b = (need - have) * block_bytes(s->fmt);
        if (used_b_ + add_b > c_.room_b) {
            if (why) *why = "the KV pool is short by " + std::to_string((long long) (used_b_ + add_b - c_.room_b)) + " bytes for slot " + std::to_string(slot) + " at " + std::to_string((long long) tokens) + " positions";
            return false;
        }
        for (int64_t k = have; k < need; ++k) s->blocks.push_back(take(s->fmt));
        return true;
    }
    // After the positions [pos0, pos0 + n) were checked for room (ensure): every block that they touch is writable. A block that other owners share (ref > 1) is replaced by a private copy.
    bool prepare_write(int slot, int64_t pos0, int n, const CopyBlock& copy, std::string* why) {
        Slot* s = at_open(slot, why);
        if (s == nullptr) return false;
        if (n < 1 || pos0 < 0) return fail(why, "prepare_write: a bad position range");
        if (!ensure(slot, pos0 + n, why)) return false;
        const int64_t b0 = pos0 / c_.align, b1 = (pos0 + n - 1) / c_.align;
        for (int64_t k = b0; k <= b1; ++k) {
            const int id = s->blocks[(size_t) k];
            if (blocks_[(size_t) id].ref <= 1) continue;
            const int64_t add_b = block_bytes(s->fmt);
            if (used_b_ + add_b > c_.room_b) return fail(why, "the KV pool is short for the private copy of block " + std::to_string(id));
            const int nid = take(s->fmt);
            if (copy && !copy(id, nid)) { release(nid); return fail(why, "the device copy of block " + std::to_string(id) + " failed"); }
            release(id);
            s->blocks[(size_t) k] = nid;
            if (s->shared > k * c_.align) s->shared = k * c_.align;   // the slot no longer shares from this block on
            ++cow_copies_;
        }
        return true;
    }
    // The logical length of the slot (the positions with a valid KV). A rewind (the tokens that the verify rejected) only moves the length; the blocks stay for the next growth.
    bool set_len(int slot, int64_t len, std::string* why) {
        Slot* s = at_open(slot, why);
        if (s == nullptr) return false;
        if (len < 0 || len > (int64_t) s->blocks.size() * c_.align) return fail(why, "set_len: the length " + std::to_string((long long) len) + " is above the blocks of slot " + std::to_string(slot));
        s->len = len;
        return true;
    }
    // A rewind to new_len: allowed down to the end of the adopted shared prefix; below it the slot would write into a shared block (the caller must start a new slot instead).
    bool rewind(int slot, int64_t new_len, std::string* why) {
        Slot* s = at_open(slot, why);
        if (s == nullptr) return false;
        if (new_len > s->len) return fail(why, "rewind: the new length " + std::to_string((long long) new_len) + " is above the length " + std::to_string((long long) s->len));
        if (new_len < s->shared) return fail(why, "rewind: the new length " + std::to_string((long long) new_len) + " is inside the shared prefix of slot " + std::to_string(slot) + " (" + std::to_string((long long) s->shared) + " positions)");
        s->len = new_len;
        return true;
    }

    // ---- the prefix cache -------------------------------------------------------------------------------------------------------------------------
    size_t kept_count() const { return kept_.size(); }
    // Keeps the first floor(n / align) blocks of the slot as a start for later prompts; tok: the tokens of those positions (n of them). No partial block is kept (a partial block is still written by the
    // slot). Returns the tokens kept (0: prefix off, or fewer than one block, or the same start is kept already). The store is cut by strata_pfx_victim (keep_max, budget).
    int64_t keep_prefix(int slot, const int32_t* tok, int64_t n, FILE* log) {
        if (!c_.prefix_on || !is_open(slot) || c_.pfx_keep_max == 0) return 0;
        Slot& s = slots_[(size_t) slot];
        const int64_t nb = std::min<int64_t>(n, s.len) / c_.align;
        if (nb < 1) return 0;
        const int64_t kn = nb * c_.align;
        for (const Kept& k : kept_) if ((int64_t) k.tok.size() == kn && k.fmt == s.fmt && std::equal(k.tok.begin(), k.tok.end(), tok)) return 0;
        Kept k;
        k.id = next_entry_++;
        if (c_.on_keep && !c_.on_keep(k.id, slot, kn)) return 0;
        k.tok.assign(tok, tok + kn);
        k.blocks.assign(s.blocks.begin(), s.blocks.begin() + nb);
        k.fmt = s.fmt;
        k.used = ++clock_;
        for (int b : k.blocks) ++blocks_[(size_t) b].ref;
        kept_.push_back(std::move(k));
        strata_pfx_rec(log, c_.engine, "KEEP", kept_.size(), (size_t) kn, c_.pfx_floor, c_.pfx_tail, (int) kept_.size() - 1, (size_t) kn);
        evict_to_limits(log);
        return kn;
    }
    // Read-only probe: longest kept start adopt_prefix would take for this slot and prompt (0: none). Does not require slot empty (used by Keep::reuse to compare against local/parked reuse).
    int64_t probe_prefix(int slot, const int32_t* prompt, size_t np) const {
        if (!c_.prefix_on || kept_.empty() || prompt == nullptr || np == 0) return 0;
        if (slot < 0 || slot >= (int) slots_.size() || !slots_[(size_t) slot].open) return 0;
        size_t hit_n = 0;
        const int idx = find_prefix_idx(slots_[(size_t) slot].fmt, prompt, np, &hit_n);
        return idx >= 0 ? (int64_t) hit_n : 0;
    }
    // A slot takes the longest kept start that the prompt begins with (strata_pfx_find): its blocks are shared (ref + 1), its length is set.
    // over == false: the slot must be open and empty. over == true: validates find + on_adopt first (leaving slot unchanged on 0), then increments kept block refs and releases old slot blocks.
    // Returns the adopted tokens (0: none). The slot's format must be the format of the kept start.
    int64_t adopt_prefix(int slot, const int32_t* prompt, size_t np, FILE* log, std::string* why, bool over = false) {
        Slot* s = at_open(slot, why);
        if (s == nullptr) return 0;
        if (!c_.prefix_on || kept_.empty()) return 0;
        if (!over && (!s->blocks.empty() || s->len != 0)) { fail(why, "adopt_prefix: slot " + std::to_string(slot) + " is not empty"); return 0; }
        size_t hit_n = 0;
        const int idx = find_prefix_idx(s->fmt, prompt, np, &hit_n);
        strata_pfx_rec(log, c_.engine, "FIND", kept_.size(), np, c_.pfx_floor, c_.pfx_tail, idx, hit_n);
        if (idx < 0) return 0;
        Kept& k = kept_[(size_t) idx];
        if (c_.on_adopt && !c_.on_adopt(k.id, slot, (int64_t) k.tok.size())) return 0;
        k.used = ++clock_;
        for (int b : k.blocks) ++blocks_[(size_t) b].ref;
        for (int b : s->blocks) release(b);
        s->blocks = k.blocks;
        s->len = (int64_t) k.tok.size();
        s->shared = s->len;
        ++adopted_;
        return s->len;
    }
    int64_t adopted_count() const { return adopted_; }
    int64_t cow_copies() const { return cow_copies_; }
    // Pool integrity check: for each block id, ref == holder count (slots + kept starts); each 0-holder id appears once in free_ids_; used_b_ == sum of bytes of blocks with >= 1 holder.
    bool audit(std::string* why = nullptr) const {
        const size_t nb = blocks_.size();
        std::vector<int> holders(nb, 0);
        for (size_t si = 0; si < slots_.size(); ++si) {
            const Slot& s = slots_[si];
            if (!s.open && !s.blocks.empty()) return fail(why, "audit: closed slot " + std::to_string(si) + " holds blocks");
            for (int b : s.blocks) {
                if (b < 0 || (size_t) b >= nb) return fail(why, "audit: slot block id out of range");
                ++holders[(size_t) b];
            }
        }
        for (size_t ki = 0; ki < kept_.size(); ++ki) {
            for (int b : kept_[ki].blocks) {
                if (b < 0 || (size_t) b >= nb) return fail(why, "audit: kept block id out of range");
                ++holders[(size_t) b];
            }
        }
        int64_t want_used = 0;
        for (size_t i = 0; i < nb; ++i) {
            if (blocks_[i].ref != holders[i]) {
                return fail(why, "audit: block " + std::to_string(i) + " ref=" + std::to_string(blocks_[i].ref) + " != holders=" + std::to_string(holders[i]));
            }
            if (holders[i] > 0) want_used += block_bytes(blocks_[i].fmt);
        }
        std::vector<int> free_cnt(nb, 0);
        for (int id : free_ids_) {
            if (id < 0 || (size_t) id >= nb) return fail(why, "audit: free_ids_ id out of range");
            ++free_cnt[(size_t) id];
        }
        for (size_t i = 0; i < nb; ++i) {
            const int want_free = holders[i] == 0 ? 1 : 0;
            if (free_cnt[i] != want_free) {
                return fail(why, "audit: block " + std::to_string(i) + " holders=" + std::to_string(holders[i]) + " free_cnt=" + std::to_string(free_cnt[i]));
            }
        }
        if (used_b_ != want_used) {
            return fail(why, "audit: used_b_=" + std::to_string(used_b_) + " != want=" + std::to_string(want_used));
        }
        return true;
    }
    // The device block pool has pages for block ids 0 .. block_id_span() - 1: the largest id that can exist is bounded by the room (every block is at least the smallest format).
    // A device pool of one format (dev_fmt >= 0) is sized by the block of that format.
    int64_t max_block_ids() const {
        if (c_.dev_fmt >= 0) { const int64_t b = fmt_block_b_[c_.dev_fmt]; return b > 0 ? c_.room_b / b : 0; }
        int64_t m = fmt_block_b_[0]; for (int f = 1; f < kMemFmts; ++f) m = std::min(m, fmt_block_b_[f]); return m > 0 ? c_.room_b / m : 0;
    }

private:
    struct Block { int ref = 0; int fmt = 0; };
    struct Slot { bool open = false; int fmt = 0; int64_t len = 0; int64_t shared = 0; std::vector<int> blocks; };
    struct Kept { int id = 0; std::vector<int32_t> tok; std::vector<int> blocks; int fmt = 0; unsigned long long used = 0; };

    static bool fail(std::string* why, const std::string& s) { if (why) *why = s; return false; }
    Slot* at(int slot, std::string* why) {
        if (slot < 0 || slot >= (int) slots_.size()) { fail(why, "slot " + std::to_string(slot) + " is not in 0 .. max_slots - 1"); return nullptr; }
        return &slots_[(size_t) slot];
    }
    Slot* at_open(int slot, std::string* why) {
        Slot* s = at(slot, why);
        if (s != nullptr && !s->open) { fail(why, "slot " + std::to_string(slot) + " is not open"); return nullptr; }
        return s;
    }
    int take(int fmt) {
        int id;
        if (!free_ids_.empty()) { id = free_ids_.back(); free_ids_.pop_back(); }
        else { id = (int) blocks_.size(); blocks_.push_back(Block()); }
        blocks_[(size_t) id].ref = 1;
        blocks_[(size_t) id].fmt = fmt;
        used_b_ += block_bytes(fmt);
        return id;
    }
    void release(int id) {
        Block& b = blocks_[(size_t) id];
        if (b.ref < 1) return;
        if (--b.ref == 0) { used_b_ -= block_bytes(b.fmt); free_ids_.push_back(id); }
    }
    int find_prefix_idx(int sfmt, const int32_t* prompt, size_t np, size_t* out_n = nullptr) const {
        std::vector<strata_pfx_ent> e(kept_.size());
        for (size_t i = 0; i < kept_.size(); ++i) {
            e[i].tok = kept_[i].tok.data();
            e[i].n = kept_[i].tok.size();
            e[i].bytes = kept_[i].blocks.size() * (unsigned long long) block_bytes(kept_[i].fmt);
            e[i].used = kept_[i].used;
            e[i].skip = kept_[i].fmt != sfmt ? 1 : 0;
        }
        const int idx = strata_pfx_find(e.data(), e.size(), prompt, np, c_.pfx_floor, c_.pfx_tail);
        if (out_n != nullptr) *out_n = idx >= 0 ? e[(size_t) idx].n : 0;
        return idx;
    }
    // The bytes that only the kept starts hold (the blocks with no slot owner): the budget of strata_pfx_victim counts them.
    void evict_to_limits(FILE* log) {
        for (;;) {
            std::vector<strata_pfx_ent> e(kept_.size());
            for (size_t i = 0; i < kept_.size(); ++i) {
                e[i].tok = kept_[i].tok.data(); e[i].n = kept_[i].tok.size(); e[i].bytes = kept_[i].blocks.size() * (unsigned long long) block_bytes(kept_[i].fmt);
                e[i].used = kept_[i].used; e[i].skip = 0;
            }
            const int v = strata_pfx_victim(e.data(), e.size(), c_.pfx_keep_max, c_.pfx_budget_b);
            if (v < 0) return;
            strata_pfx_rec(log, c_.engine, "VICTIM", kept_.size(), 0, c_.pfx_floor, c_.pfx_tail, v, kept_[(size_t) v].tok.size());
            for (int b : kept_[(size_t) v].blocks) release(b);
            if (c_.on_evict) c_.on_evict(kept_[(size_t) v].id);
            kept_.erase(kept_.begin() + v);
        }
    }

    Cfg c_;
    int64_t fmt_block_b_[kMemFmts] = {0, 0, 0, 0};
    int64_t used_b_ = 0;
    std::vector<Block> blocks_;
    std::vector<int> free_ids_;
    std::vector<Slot> slots_;
    std::vector<Kept> kept_;
    unsigned long long clock_ = 0;
    int next_entry_ = 0;
    int64_t adopted_ = 0, cow_copies_ = 0;
};

// ---- 2. the room: the mapped prefix of one VmmPool ---------------------------------------------------------------------------------------------------
// The KV pool `kv` is a VmmPool whose contents the caller manages (no expert table): its mapped part is the room of the session, a prefix of one range.
// mem_grow: the table is short by `short_bytes` (the text of ensure). The chunks come in this order: (1) the chunks that kv holds as donated (the
// donor pool gave them), (2) the chunks that the donor gives now: the rule strata_kv_pool_need_chunks says how many are still missing, and
// reclaim(need_chunks) is the call of the caller that takes them from the expert pool (the pool function reclaim_chunks, run by the mover) and hands
// them to kv with kv.donate_chunk; it returns how many it gave, (3) new chunks from the OS, at most the free room above the floor (avail - floor_b).
// avail and floor_b are ARGUMENTS (the plan value in a gate job, a free-memory read only in a live job): this function reads no memory of the card.
// Returns the chunks that were mapped; the room of the table is set to the mapped bytes of kv (also when 0 chunks were mapped).
template <class ReclaimFn>
inline int64_t mem_grow(SessionMem& m, VmmPool& kv, int64_t short_bytes, unsigned long long avail, unsigned long long floor_b, ReclaimFn&& reclaim) {
    const uint64_t gran = kv.granularity();
    if (gran == 0 || short_bytes <= 0) return 0;
    const int64_t missing = (short_bytes + (int64_t) gran - 1) / (int64_t) gran;
    const long long need = strata_kv_pool_need_chunks(missing, (long long) kv.donated_chunk_count(), avail, floor_b, gran);
    if (need > 0) (void) reclaim((int64_t) need);
    int64_t n = kv.map_tail(missing, false);                       // the donated chunks first
    const int64_t os_room = (int64_t) (strata_kv_pool_free_room(avail, floor_b) / gran);
    if (n < missing && os_room > 0) n += kv.map_tail(std::min(missing - n, os_room), true);   // then new chunks, only inside the free room
    m.set_room((int64_t) kv.mapped_bytes());
    return n;
}
// mem_shrink: a conversation ended. Gives up to `give_chunks` chunks of the tail of kv back (to its donor list, or to the OS), never below the room that
// the table still needs (min_room_bytes) and never below the floor of the pool (unmap_tail). The caller then returns the donated chunks to the expert pool.
// Returns the chunks that were unmapped.
inline int64_t mem_shrink(SessionMem& m, VmmPool& kv, int64_t give_chunks, bool release_to_os) {
    const uint64_t gran = kv.granularity();
    if (gran == 0 || give_chunks <= 0) return 0;
    const int64_t keep = (m.min_room_bytes() + (int64_t) gran - 1) / (int64_t) gran;
    const int64_t spare = kv.mapped_chunks() > keep ? kv.mapped_chunks() - keep : 0;
    const int64_t n = kv.unmap_tail(std::min(give_chunks, spare), release_to_os);
    m.set_room((int64_t) kv.mapped_bytes());
    return n;
}

// ---- 3. the clamp ----------------------------------------------------------------------------------------------------------------------------------
// A grow that is a little short: the most cells that fit, on a grid. fits(c) is true when a table of c cells fits the room (it must not be true for a
// larger c when it is false for a smaller one). Result: `cells` when it fits. Else, when min_cells (the cells that the slot needs NOW) is below cells
// and fits: the largest multiple of grid, above min_cells and below cells, that fits (a binary search), else min_cells. -1: nothing fits, or no
// clamp is allowed (min_cells not in 1 .. cells - 1): the caller refuses or waits. grid: pair.kv.align_tokens (data).
template <class Fits>
inline int64_t mem_clamp_cells(int64_t min_cells, int64_t cells, int64_t grid, Fits&& fits) {
    if (cells < 1) return -1;
    if (fits(cells)) return cells;
    if (min_cells < 1 || min_cells >= cells || !fits(min_cells)) return -1;
    const int64_t g = grid < 1 ? 1 : grid;
    int64_t best = min_cells;
    for (int64_t lo = min_cells / g + 1, hi = (cells - 1) / g; lo <= hi;) {
        const int64_t mid = lo + (hi - lo) / 2;
        if (fits(mid * g)) { best = mid * g; lo = mid + 1; }
        else hi = mid - 1;
    }
    return best;
}

// ---- 4. the calls to the family port -------------------------------------------------------------------------------------------------------------------
// The state of a slot from the spec rows (strata_family.spec). slot_b: the bytes of all rows. image_b: the bytes of the rows with in_image = 1 (the
// kept-start image). A row with no name, or with a rollback method that is not one of the 5, is refused with its name (the PORT rule: a row that is
// not set is refused). A paged kind has bytes_slot 0: the block table holds its bytes.
struct MemState { uint64_t slot_b = 0; uint64_t image_b = 0; int n_rows = 0; };
inline bool mem_state_from_spec(strata_family* f, MemState* out, std::string* why) {
    if (f == nullptr || f->spec == nullptr) { if (why) *why = "the family has no spec call"; return false; }
    int n = 0;
    const strata_fam_state* rows = f->spec(f, &n);
    if (rows == nullptr || n < 0) { if (why) *why = "the family gave no spec rows"; return false; }
    MemState s;
    for (int i = 0; i < n; ++i) {
        const strata_fam_state& r = rows[i];
        if (r.name == nullptr || r.name[0] == '\0') { if (why) *why = "spec row " + std::to_string(i) + " has no name"; return false; }
        if (r.rollback < STRATA_FAM_RB_LENGTH || r.rollback > STRATA_FAM_RB_RING_BACKUP) {
            if (why) *why = std::string("spec row ") + r.name + " has no rollback method";
            return false;
        }
        s.slot_b += r.bytes_slot;
        if (r.in_image != 0) s.image_b += r.bytes_slot;
    }
    s.n_rows = n;
    if (out != nullptr) *out = s;
    return true;
}

// The ONE commit of a verify window (design section 2, rule 1: the loop calls family.commit, then drafter.result; no other call commits).
// The rows [pos0, pos0 + n_win) of the slot were run; the family keeps the first n_keep of them (n_keep 0 .. n_win). The family rolls back its state kinds
// (family.commit); then the table sets the length to pos0 + n_keep. A length below the shared prefix is refused BEFORE the family is called (nothing changed).
inline bool mem_commit(SessionMem& m, strata_family* f, int slot, int64_t pos0, int n_keep, std::string* why) {
    auto fail = [&](const std::string& s) { if (why) *why = s; return false; };
    if (f == nullptr || f->commit == nullptr) return fail("the family has no commit call");
    if (!m.is_open(slot)) return fail("slot " + std::to_string(slot) + " is not open");
    if (n_keep < 0 || pos0 < 0) return fail("mem_commit: a bad window");
    const int64_t new_len = pos0 + n_keep;
    if (new_len > m.capacity(slot)) return fail("mem_commit: the length " + std::to_string((long long) new_len) + " is above the blocks of slot " + std::to_string(slot));
    if (new_len < m.shared_tokens(slot)) return fail("mem_commit: the length " + std::to_string((long long) new_len) + " is inside the shared prefix of slot " + std::to_string(slot));
    if (f->commit(f, slot, n_keep) != 0) return fail("the family refused the commit of slot " + std::to_string(slot));
    return m.set_len(slot, new_len, why);
}

// A save buffer or park payload has the full spec size. A retained image must match the used length exactly.
inline bool mem_image_size(strata_family* f, uint64_t spec, const uint8_t* data, size_t& used) {
    if (spec > SIZE_MAX || (spec && !data)) return false;
    if (!spec || !f->image_used) { used = static_cast<size_t>(spec); return true; }
    const int64_t n = f->image_used(f, data);
    if (n <= 0 || static_cast<uint64_t>(n) > spec) return false;
    used = static_cast<size_t>(n);
    return true;
}

inline bool mem_image_valid(strata_family* f, uint64_t spec, const std::vector<uint8_t>& image) {
    size_t used;
    if (image.empty()) return spec == 0;
    return image.size() <= spec && mem_image_size(f, spec, image.data(), used) && used == image.size();
}

// Only the save needs spec-sized scratch. Without the hook the family still receives a zero-filled image.
inline bool mem_take_image(strata_family* f, uint64_t spec, const std::function<int(void*)>& save, std::vector<uint8_t>* out) {
    out->clear();
    if (spec > SIZE_MAX) return false;
    if (!spec || !f->image_used) {
        out->assign(static_cast<size_t>(spec), 0);
        if (save(spec ? out->data() : nullptr) != 0) { out->clear(); return false; }
        return true;
    }
    std::unique_ptr<uint8_t[]> scratch(new uint8_t[spec]);
    size_t used;
    if (save(scratch.get()) != 0 || !mem_image_size(f, spec, scratch.get(), used)) return false;
    out->assign(scratch.get(), scratch.get() + used);
    return true;
}

// The kept-start images through the family port. bind() sets the three callbacks of a Cfg: on_keep keeps the used bytes of family.save,
// on_adopt calls family.restore from it, on_evict frees it. A family that returns -1 (save or restore) makes keep or adopt do nothing: no share for it.
// image_b 0 (no kind is in the image): the callbacks do nothing and say yes. The object and the family must outlive the table.
class MemImages {
public:
    void bind(SessionMem::Cfg* c, strata_family* f, uint64_t image_b) {
        f_ = f; image_b_ = image_b;
        c->on_keep = [this](int entry, int slot, int64_t n) {
            if (image_b_ == 0) return true;
            std::vector<uint8_t> img;
            if (!mem_take_image(f_, image_b_, [&](void* b) { return f_->save(f_, slot, n, b); }, &img)) return false;
            img_[entry] = std::move(img);
            return true;
        };
        c->on_adopt = [this](int entry, int slot, int64_t n) {
            if (image_b_ == 0) return true;
            auto it = img_.find(entry);
            return it != img_.end() && mem_image_valid(f_, image_b_, it->second) &&
                   f_->restore(f_, slot, n, it->second.data()) == 0;
        };
        c->on_evict = [this](int entry) { img_.erase(entry); };
    }
    size_t count() const { return img_.size(); }
    uint64_t total_bytes() const { uint64_t n = 0; for (const auto& kv : img_) n += kv.second.size(); return n; }
    void clear() { img_.clear(); }

private:
    strata_family* f_ = nullptr;
    uint64_t image_b_ = 0;
    std::map<int, std::vector<uint8_t>> img_;
};

}  // namespace strata::one

#endif  // STRATA_ONE_SESSION_MEM_HPP
