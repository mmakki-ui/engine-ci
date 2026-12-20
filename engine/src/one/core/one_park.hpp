/* core/one_park.hpp - one/core: the park store of the one engine: the parked conversations in host RAM and the disk layer (core/one_conv_disk.hpp). ASD-STE100.
 * Host code only (C++17). No model name, no PC value, no env read, no engine type. Lifted from core/one_serve_keep.hpp with no change of the bodies
 * (HOST-I, rows E5-R3-INK-023 to 025): the one serve loop (core/one_serve_keep.hpp Keep) and the old Inkling2 loop (inkling2/ink_one_conv.h) call this
 * ONE store. The header is small on purpose: an adapter includes it without the serve loop. ParkConfig::tag is the tag of the log lines. */
#ifndef STRATA_ONE_PARK_HPP
#define STRATA_ONE_PARK_HPP

#include <algorithm>
#include <climits>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "one_clock.hpp"         // now_s
#include "one_conv_disk.hpp"     // ConvDisk, ConvPic: the disk layer of the park store
#include "one_parked.hpp"        // ParkedState
#include "one_prefix.hpp"        // strata_pfx_ent, strata_pfx_find, strata_pfx_victim, strata_pfx_rec

namespace strata {
namespace one {
namespace serve {

/* ---------------------------------------------------------------------------------------------------------------------------------------------- */
/* 1. the park store (lifted from the adapter class Store of inkling2/ink_one_conv.h; the backend calls are the 5 calls of ParkPort)                  */
/* ---------------------------------------------------------------------------------------------------------------------------------------------- */

/* The calls of the family wrap for a parked conversation. A call that is not set means: the family cannot do it (the store is off). */
struct ParkPort {
    std::function<bool()> can_park;
    std::function<std::string()> layout_identity;   /* what the bytes mean on this load: "" = this load cannot export a conversation */
    std::function<std::unique_ptr<ParkedState>(int slot, int n)> park;                     /* the slot's conversation of n tokens, copied out; null = cannot */
    std::function<std::unique_ptr<ParkedState>(const uint8_t* p, size_t n)> from_bytes;    /* the state from the bytes of a file; null = not for this layout */
    std::function<bool(int slot, int n, const ParkedState& st)> can_unpark;                /* pure read-only check: can this state go into this slot now? Writes nothing; not set = "yes" (Contract P) */
    std::function<bool(int slot, int n, ParkedState& st)> unpark;                          /* Contract P: write it back into the slot; false = the state of the slot is not defined; the caller resets the slot and reads from the start */
    bool park_full_prefix = false;   /* true: state carries checkpoints() so Keep parks full cached_prefix (covering both continuations and checkpoint repeats) */
};

struct Parked {
    std::vector<int32_t> prefix;          /* the tokens that the parked state covers (the checkpoint prefix) */
    std::unique_ptr<ParkedState> st;
    size_t bytes = 0;
    double used = 0.0;
    bool pinned = false;                  /* true: shared-start entry managed by keep_shared/adopt_shared (Ruling AL.1 C2 form b) */
    uint64_t pfx_stamp = 0;               /* logical use clock for strata_pfx_victim */
    bool ladder = false;                  /* true: automatic pfx_step ladder rung; collapses to winning rung on first adoption */
};

/* The RAM park list sized from the free RAM (unit Q4HOT, order of Mo O-08.1: each number is a data row). The rule of the old program (#3493,
 * auto_conversation_cache_mib): pct percent of the RAM above min_free_mib, at most cap_mib, in steps of step_mib, and 0 (off) when less than min_mib is left to give.
 * avail_b <= 0 (no telemetry) gives 0. No env read, no model name. */
struct ParkAutoRows {
    int64_t min_free_mib = 0, pct = 0, cap_mib = 0, min_mib = 0, step_mib = 0;
};
inline int64_t park_auto_ram_mib(int64_t avail_b, const ParkAutoRows& r) {
    if (avail_b <= 0 || r.pct <= 0 || r.cap_mib <= 0) return 0;
    const int64_t usable = (avail_b >> 20) - r.min_free_mib;
    if (usable <= 0) return 0;
    int64_t mib = usable * r.pct / 100;
    if (mib > r.cap_mib) mib = r.cap_mib;
    if (r.step_mib > 0) mib -= mib % r.step_mib;
    return mib >= r.min_mib && mib > 0 ? mib : 0;
}
/* The size from the LIVE reading of MemAvailable (core/one_store.hpp mem_available_bytes(), read after the model load). ~0 = the reading is not known: 0 (off), as in the old rule
 * (conversation_memory.hpp:131-133). The floor is the owner floor row (owner.min_avail_ram_gb, in MiB here): one RAM floor for the whole core, no second row. */
inline int64_t park_auto_live_mib(uint64_t live_avail_b, int64_t owner_floor_mib, ParkAutoRows r) {
    if (live_avail_b == ~uint64_t{0}) return 0;
    r.min_free_mib = owner_floor_mib;
    return park_auto_ram_mib(static_cast<int64_t>(live_avail_b > (uint64_t{1} << 62) ? (uint64_t{1} << 62) : live_avail_b), r);
}

/* The numbers of the store are data. A value of 0 is "off" (ram_bytes) or "not set" (cap). */
struct ParkConfig {
    std::string dir;              /* "" = no disk layer (the caller reads the switch and the flag; this file reads no switch) */
    int64_t cap_bytes = 0;        /* the cap of the folder; 0 = cap_default */
    int64_t cap_default = 0;      /* the cap when the caller gives none (a data row); 0 with cap_bytes 0 = the disk layer stays off */
    int64_t ram_bytes = 0;        /* the RAM park list; 0 = none */
    int min_tokens = 1;           /* the shortest conversation worth parking */
    size_t oversize_keep = 64;    /* how many measured oversize prefixes the store remembers (oldest out first) */
    /* The one place where the data row oversize_keep enters the config: a value above 0 sets it; 0 or no row keeps the store default. */
    void set_oversize_keep_row(double v) { if (v > 0.0) oversize_keep = static_cast<size_t>(v); }
    const char* tag = "one-serve";   /* the tag of the log lines, "[<tag>] ...": data of the caller (a static text) */
    std::function<std::string()> identity;   /* the engine and model part of the identity string; called only when the disk layer is on */
};

class ParkStore {
public:
    /* Bound by the main once per model. Resolve only for a configured disk. */
    std::function<std::string()> model_identity;

    /* One start call. Returns the state of the disk layer. log: the lines for the log file (NULL: none). clock: seconds. */
    bool start(const ParkPort& port, ParkConfig cfg, std::function<double()> clock, std::FILE* log) {
        parked_.clear();   /* a start is a full start: nothing of an earlier load stays (a swap starts the store again) */
        parked_bytes_ = 0;
        oversize_.clear();
        oversize_skips_ = 0;
        disk_on_ = false;
        cfg_ = cfg;
        disk_ = ConvDisk{};
        port_ = port;
        clock_ = clock ? clock : std::function<double()>(now_s);
        log_ = log;
        tag_ = cfg.tag != nullptr ? cfg.tag : "one-serve";
        min_tokens_ = std::max(1, cfg.min_tokens);
        oversize_keep_ = std::max<size_t>(1, cfg.oversize_keep);
        ram_budget_ = static_cast<size_t>(std::max<int64_t>(0, cfg.ram_bytes));
        if (!port_.can_park || !port_.can_park()) ram_budget_ = 0;   /* a load that cannot park keeps nothing in RAM */
        if (cfg.dir.empty()) return false;
        const int64_t cap = cfg.cap_bytes > 0 ? cfg.cap_bytes : cfg.cap_default;
        if (cap <= 0) { lg("[%s] conversation cache: no cap is set: not used\n", tag_); return false; }
        const std::string bid = port_.layout_identity ? port_.layout_identity() : std::string();
        if (bid.empty()) {
            lg("[%s] conversation cache: this load cannot export a conversation (layer split, the elastic tiers, or a backend without the hooks): no file is written or read\n", tag_);
            return false;
        }
        if (model_identity && model_id_.empty()) {
            model_id_ = model_identity();
            if (model_id_.empty()) {
                lg("[%s] conversation cache: incomplete model identity: disk off\n", tag_);
                return false;
            }
        }
        // A live drafter may have the same layout as its predecessor. Start cold
        // every time and keep its files distinct from a subsequent model boot.
        const std::string id = model_id_ + (drafter_swapped_ ? "drafter-swap;" : "") +
                               (cfg.identity ? cfg.identity() : std::string()) + bid;
        std::string derr;
        disk_on_ = disk_.open(cfg.dir, static_cast<uint64_t>(cap), id, derr, drafter_swapped_);
        if (!disk_on_) lg("[%s] conversation cache: %s: not used\n", tag_, derr.c_str());
        else lg("[%s] conversation cache on: %s, %zu conversation file(s), %.0f of %.0f MiB (%zu of another build / damaged removed)\n", tag_, cfg.dir.c_str(),
                disk_.count(), disk_.total_bytes() / 1048576.0, disk_.cap() / 1048576.0, disk_.dropped());
        return disk_on_;
    }

    bool on() const { return ram_budget_ > 0 || disk_on_; }
    bool disk_on() const { return disk_on_; }
    bool park_full_prefix() const { return port_.park_full_prefix; }
    bool port_ready() const { return static_cast<bool>(port_.can_park) && port_.can_park() && static_cast<bool>(port_.park) && static_cast<bool>(port_.unpark); }
    bool has_shared() const { for (const auto& p : parked_) if (p.pinned) return true; return false; }
    bool has_ladder() const { for (const auto& p : parked_) if (p.pinned && p.ladder) return true; return false; }
    size_t shared_count() const { size_t n = 0; for (const auto& p : parked_) if (p.pinned) ++n; return n; }
    uint64_t oversize_skips() const { return oversize_skips_; }   /* how many park copies the oversize skip saved since start */
    size_t oversize_keep_cap() const { return oversize_keep_; }   /* how many measured oversize prefixes the store remembers: the value of ParkConfig::oversize_keep at the last start (test read) */
    size_t parked_count() const { size_t n = 0; for (const auto& p : parked_) if (!p.pinned) ++n; return n; }
    size_t parked_bytes() const { return parked_bytes_; }
    const ConvDisk& disk() const { return disk_; }
    bool has_prefix(const std::vector<int32_t>& prefix) {
        for (const auto& p : parked_) if (!p.pinned && p.prefix == prefix) return true;
        return ram_budget_ == 0 && disk_on_ && disk_.covered(prefix, none_);   /* the old rule: only a disk only store answers from a file */
    }

    /* ---- C2 form (b): shared starts through ParkPort, independent of on() (Ruling AL.1 C2, AN.2 item 4) ---- */
    int64_t keep_shared(int slot, const int32_t* tok, int64_t n, int floor, int keep_max, uint64_t budget_b, std::FILE* log = nullptr, bool is_ladder = false) {
        if (!port_ready() || tok == nullptr || n <= 0 || n > static_cast<int64_t>(INT_MAX) || keep_max <= 0 || budget_b == 0) return 0;
        if (n < static_cast<int64_t>(std::max(0, floor))) return 0;
        const size_t nu = static_cast<size_t>(n);
        for (auto& p : parked_) {
            if (p.pinned && p.prefix.size() == nu && std::equal(p.prefix.begin(), p.prefix.end(), tok)) {
                p.pfx_stamp = ++pfx_clock_;
                p.used = clock_();
                if (!is_ladder) p.ladder = false;
                return n;
            }
        }
        auto st = port_.park(slot, static_cast<int>(n));
        if (!st) return 0;
        const size_t b = st->bytes();
        if (b > budget_b) return 0;
        Parked pc;
        pc.prefix.assign(tok, tok + nu);
        pc.st = std::move(st);
        pc.bytes = b;
        pc.used = clock_();
        pc.pinned = true;
        pc.ladder = is_ladder;
        pc.pfx_stamp = ++pfx_clock_;
        parked_.push_back(std::move(pc));
        for (;;) {
            std::vector<size_t> idxs;
            std::vector<strata_pfx_ent> ents;
            pinned_entries(-1, idxs, ents);
            const int v = strata_pfx_victim(ents.data(), ents.size(), static_cast<size_t>(keep_max), static_cast<unsigned long long>(budget_b));
            if (v < 0) break;
            const size_t drop_i = idxs[static_cast<size_t>(v)];
            strata_pfx_rec(log != nullptr ? log : log_, "one", "VICTIM", ents.size(), 0, static_cast<size_t>(std::max(0, floor)), 0, v, parked_[drop_i].prefix.size());
            parked_.erase(parked_.begin() + static_cast<std::ptrdiff_t>(drop_i));
        }
        strata_pfx_rec(log != nullptr ? log : log_, "one", "HOLD", shared_count(), nu, static_cast<size_t>(std::max(0, floor)), 0, static_cast<int>(shared_count()) - 1, nu);
        return n;
    }

    /* Read-only probe of the longest pinned shared start adopt_shared would take for `slot` (0: none). Uses inclusive floor (>= floor -> fl = floor - 1 for strict strata_pfx_holds). */
    int64_t probe_shared(int slot, const int32_t* prompt, size_t np, int floor, int tail) const {
        if (!port_ready() || prompt == nullptr || np == 0) return 0;
        std::vector<size_t> idxs;
        std::vector<strata_pfx_ent> ents;
        pinned_entries(slot, idxs, ents);
        if (ents.empty()) return 0;
        const size_t fl = floor > 0 ? static_cast<size_t>(floor - 1) : 0;
        const size_t tl = static_cast<size_t>(std::max(1, tail));
        const int best = strata_pfx_find(ents.data(), ents.size(), prompt, np, fl, tl);
        return best >= 0 ? static_cast<int64_t>(ents[static_cast<size_t>(best)].n) : 0;
    }

    /* Adopt the longest pinned shared start that `slot` can take. Returns >0 tokens adopted, 0 on clean no (no unpark ran), or -1 if port_.unpark ran and failed (slot state lost; Contract P/S). */
    int64_t adopt_shared(int slot, const int32_t* prompt, size_t np, int floor, int tail, std::FILE* log = nullptr, bool collapse_ladder = false) {
        if (!port_ready() || prompt == nullptr || np == 0) return 0;
        std::vector<size_t> idxs;
        std::vector<strata_pfx_ent> ents;
        pinned_entries(slot, idxs, ents);
        if (ents.empty()) return 0;
        /* keep_shared accepts n >= floor; strata_pfx_holds checks e->n > fl, so fl = floor - 1 makes n == floor adoptable (KEEPREVIEW H3). */
        const size_t fl = floor > 0 ? static_cast<size_t>(floor - 1) : 0;
        const size_t tl = static_cast<size_t>(std::max(1, tail));
        const int best = strata_pfx_find(ents.data(), ents.size(), prompt, np, fl, tl);
        strata_pfx_rec(log != nullptr ? log : log_, "one", "FIND", ents.size(), np, fl, tl, best, best >= 0 ? ents[static_cast<size_t>(best)].n : 0);
        if (best < 0) return 0;
        const size_t hit_i = idxs[static_cast<size_t>(best)];
        Parked& hit = parked_[hit_i];
        if (hit.prefix.size() > static_cast<size_t>(INT_MAX)) return 0;
        const int n = static_cast<int>(hit.prefix.size());
        if (!port_.unpark(slot, n, *hit.st)) return -1;
        hit.pfx_stamp = ++pfx_clock_;
        hit.used = clock_();
        if (collapse_ladder && hit.ladder) {
            hit.ladder = false;
            for (size_t i = parked_.size(); i-- > 0;) {
                if (i != hit_i && parked_[i].pinned && parked_[i].ladder) {
                    parked_.erase(parked_.begin() + static_cast<std::ptrdiff_t>(i));
                }
            }
        }
        return static_cast<int64_t>(n);
    }

    void drop_shared() {
        parked_.erase(std::remove_if(parked_.begin(), parked_.end(), [](const Parked& p) { return p.pinned; }), parked_.end());
    }

    /* The slot's conversation (its checkpoint covers `prefix`) goes to host RAM, or to a file when there is no RAM cache. False: nothing parked. */
    bool park_current(int slot, const std::vector<int32_t>& prefix) {
        const int n = static_cast<int>(prefix.size());
        if (!on() || n < min_tokens_ || !port_.park) return false;
        for (auto& p : parked_) if (!p.pinned && p.prefix == prefix) { p.used = clock_(); return false; }   /* already parked */
        if (ram_budget_ == 0 && disk_.covered(prefix, none_)) return false;                    /* disk only: already in a file */
        if (oversize_skip(prefix)) return false;   /* this exact prefix was measured above the RAM cache before: a file has it, or no file is on; a copy off the card gains nothing */
        auto st = port_.park(slot, n);
        if (!st) return false;
        if (ram_budget_ == 0) {   /* disk only: the file is the only place the conversation can go before its slot is overwritten */
            disk_write(prefix, *st, slot, "slot overwritten");
            return true;
        }
        const size_t b = st->bytes();
        if (b > ram_budget_) {
            lg("[%s] a conversation of %d tokens (%.0f MiB) does not fit the %.0f MiB slot cache: not parked\n", tag_, n, b / 1048576.0, ram_budget_ / 1048576.0);
            oversize_note(prefix, b);   /* the measured size of this prefix: the next park of the same prefix, if a file covers it, needs no copy */
            disk_write(prefix, *st, slot, "does not fit the RAM park cache");
            return false;
        }
        make_room(b);
        Parked pc;
        pc.prefix = prefix;
        pc.st = std::move(st);
        pc.bytes = b;
        pc.used = clock_();
        parked_.push_back(std::move(pc));
        parked_bytes_ += b;
        lg("[%s] slot %d: conversation of %d tokens parked in host RAM (%.0f MiB; %zu parked, %.0f of %.0f MiB)\n", tag_, slot, n, b / 1048576.0,
           parked_count(), parked_bytes_ / 1048576.0, ram_budget_ / 1048576.0);
        return true;
    }

    /* A conversation this prompt starts with, longer than `best_here` and shorter than the prompt: from the RAM list first, else from a file.
     * True: `out` holds it and `len` is its length; the RAM entry is removed from the list. The caller then parks its own slot and calls unpark. */
    bool find(int slot, const std::vector<int32_t>& ids, int best_here, Parked& out, int& len) {
        if (!on()) return false;
        const int prompt_len = static_cast<int>(ids.size());
        int pi = -1, pl = 0;
        for (size_t i = 0; i < parked_.size(); ++i) {
            if (parked_[i].pinned) continue;
            const auto& pp = parked_[i].prefix;
            const int n = static_cast<int>(pp.size());
            if (n > pl && n > best_here && n < prompt_len && std::equal(pp.begin(), pp.end(), ids.begin())) {
                pi = static_cast<int>(i);
                pl = n;
                continue;
            }
            if (parked_[i].st) {
                const std::vector<int> cks = parked_[i].st->checkpoints();
                if (!cks.empty() && prompt_len > 1) {
                    const int lim = std::min(n, prompt_len - 1);
                    int cand = 0;
                    for (int c : cks) if (c > pl && c > best_here && c <= lim && c > cand) cand = c;
                    if (cand > 0) {
                        const int common = static_cast<int>(std::mismatch(pp.begin(), pp.begin() + lim, ids.begin()).first - pp.begin());
                        int hit = 0;
                        for (int c : cks) if (c > pl && c > best_here && c <= common && c > hit) hit = c;
                        if (hit > 0) { pi = static_cast<int>(i); pl = hit; }
                    }
                }
            }
        }
        if (pi < 0 && disk_on_) {
            std::vector<uint8_t> payload;
            std::string fnote;
            int fn = 0;
            const double t0 = clock_();
            if (disk_.load_best(ids, none_, payload, fn, fnote, std::max(best_here, pl))) {
                auto st = port_.from_bytes ? port_.from_bytes(payload.data(), payload.size()) : nullptr;
                if (st && prompt_len > fn) {
                    out.prefix.assign(ids.begin(), ids.begin() + fn);
                    out.bytes = payload.size();
                    out.st = std::move(st);
                    len = fn;
                    lg("[%s] slot %d: conversation of %d tokens read from the conversation cache (%.0f MiB, %.2f s)\n", tag_, slot, fn, payload.size() / 1048576.0, clock_() - t0);
                    return true;
                }
                lg("[%s] slot %d: the conversation file of %d tokens does not fit this engine's layout: not used\n", tag_, slot, fn);
            } else if (!fnote.empty()) {
                lg("[%s] %s\n", tag_, fnote.c_str());
            }
            return false;
        }
        if (pi < 0) return false;
        Parked& hit = parked_[static_cast<size_t>(pi)];
        if (pl < static_cast<int>(hit.prefix.size()) && hit.st) {
            auto cp = hit.st->clone();
            if (cp) {
                hit.used = clock_();
                out.prefix.assign(hit.prefix.begin(), hit.prefix.begin() + static_cast<std::ptrdiff_t>(pl));
                out.bytes = cp->bytes();
                out.st = std::move(cp);
                out.used = hit.used;
                len = pl;
                return true;
            }
        }
        out = std::move(hit);
        forget(static_cast<size_t>(pi));
        if (pl < static_cast<int>(out.prefix.size())) out.prefix.resize(static_cast<size_t>(pl));
        len = pl;
        return true;
    }

    bool unpark(int slot, int n, Parked& taken) { return port_.unpark && taken.st && port_.unpark(slot, n, *taken.st); }

    /* Keep the final family port and its budgets through a drafter-only swap.
     * start re-reads the layout after Keep refreshes the image size. */
    void restart_drafter() {
        drafter_swapped_ = true;
        start(port_, cfg_, clock_, log_);
    }

    /* Stop before teardown. Only start can enable the store again. */
    void invalidate(const char* why) {
        const bool was_on = on();
        parked_.clear();
        parked_bytes_ = 0;
        ram_budget_ = 0;
        disk_on_ = false;
        if (was_on) lg("[%s] conversation cache stopped for this run (%s)\n", tag_, why);
    }

    /* The engine stops: every slot that is not running parks (`slot_prefix(s)` gives its checkpoint prefix, null when the slot runs), then the RAM list goes
     * to files, newest first. At most one cap's worth is written in this pass. */
    template <class SlotPrefix>
    void stop_pass(int slots, SlotPrefix slot_prefix) {
        if (!disk_on_) return;
        const uint64_t w0 = disk_.written_bytes();
        for (int s = 0; s < slots && disk_.written_bytes() - w0 < disk_.cap(); ++s) {
            if (const std::vector<int32_t>* p = slot_prefix(s)) park_current(s, *p);
        }
        std::vector<size_t> order(parked_.size());
        for (size_t i = 0; i < order.size(); ++i) order[i] = i;
        std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return parked_[a].used > parked_[b].used; });
        for (size_t i : order) {
            if (parked_[i].pinned) continue;
            if (disk_.written_bytes() - w0 >= disk_.cap()) break;
            if (parked_[i].st) disk_write(parked_[i].prefix, *parked_[i].st, -1, "engine stopping");
        }
    }

private:
    void lg(const char* f, ...) const {
        if (log_ == nullptr) return;
        va_list ap;
        va_start(ap, f);
        std::vfprintf(log_, f, ap);
        va_end(ap);
    }
    /* The conversation goes to a file only when it leaves memory (the RAM cache drops it, it does not fit, the engine stops, or there is no RAM cache and the slot is overwritten). */
    void disk_write(const std::vector<int32_t>& prefix, const ParkedState& st, int slot, const char* why) {
        if (!disk_on_ || disk_.covered(prefix, none_)) return;
        const double t0 = clock_();
        std::vector<uint8_t> bytes;
        std::string derr;
        char who[24] = "";
        if (slot >= 0) std::snprintf(who, sizeof who, "slot %d: ", slot);
        if (st.serialize(bytes) && disk_.save(prefix, none_, bytes.data(), bytes.size(), derr))
            lg("[%s] %sconversation of %zu tokens written to the conversation cache (%s; %.0f MiB, %.2f s; %zu file(s), %.0f of %.0f MiB)\n", tag_, who, prefix.size(), why,
               bytes.size() / 1048576.0, clock_() - t0, disk_.count(), disk_.total_bytes() / 1048576.0, disk_.cap() / 1048576.0);
        else
            lg("[%s] %sconversation of %zu tokens not written to the conversation cache (%s)%s%s\n", tag_, who, prefix.size(), why, derr.empty() ? "" : ": ", derr.c_str());
    }
    /* Build the pinned shared-start entry list for strata_pfx_find / strata_pfx_victim. When slot >= 0, skip entries for which port_.can_unpark says no (Contract P). */
    void pinned_entries(int slot, std::vector<size_t>& idxs, std::vector<strata_pfx_ent>& ents) const {
        idxs.clear();
        ents.clear();
        for (size_t i = 0; i < parked_.size(); ++i) {
            if (!parked_[i].pinned) continue;
            if (slot >= 0 && !parked_[i].st) continue;
            idxs.push_back(i);
            strata_pfx_ent e;
            e.tok = parked_[i].prefix.data();
            e.n = parked_[i].prefix.size();
            e.bytes = static_cast<unsigned long long>(parked_[i].bytes);
            e.used = static_cast<unsigned long long>(parked_[i].pfx_stamp);
            e.skip = 0;
            if (slot >= 0 && port_.can_unpark) {
                if (e.n > static_cast<size_t>(INT_MAX) || !port_.can_unpark(slot, static_cast<int>(e.n), *parked_[i].st)) {
                    e.skip = 1;
                }
            }
            ents.push_back(e);
        }
    }
    void forget(size_t i) {
        if (!parked_[i].pinned) parked_bytes_ -= parked_[i].bytes;
        parked_.erase(parked_.begin() + static_cast<std::ptrdiff_t>(i));
    }
    void make_room(size_t need) {
        while (parked_bytes_ + need > ram_budget_) {
            size_t lru = parked_.size();
            for (size_t i = 0; i < parked_.size(); ++i) {
                if (parked_[i].pinned) continue;
                if (lru == parked_.size() || parked_[i].used < parked_[lru].used) lru = i;
            }
            if (lru == parked_.size()) break;
            lg("[%s] parked conversation of %zu tokens dropped (the budget is full)\n", tag_, parked_[lru].prefix.size());
            if (parked_[lru].st) disk_write(parked_[lru].prefix, *parked_[lru].st, -1, "dropped from the RAM park cache");
            forget(lru);
        }
    }

    ParkConfig cfg_;
    std::string model_id_;
    bool drafter_swapped_ = false;
    ParkPort port_;
    std::function<double()> clock_ = now_s;
    std::FILE* log_ = nullptr;
    const char* tag_ = "one-serve";
    int min_tokens_ = 1;
    /* One measured oversize prefix: its token count, two hashes of its tokens, and the bytes that the family port measured for it.
     * With the disk layer off, the hashes are the only proof that a prefix is the same. Two 64-bit hashes make a collision unlikely. The estimate is about 2^-128 for each pair if the 2 hashes were independent.
     * Nobody proved this: both are xor-multiply hashes over the same bytes (DSPARK review minor 3). With the disk layer on, disk_.covered() checks the real tokens as well. */
    struct Oversize { size_t n; uint64_t h1, h2; size_t bytes; };
    static void prefix_hash(const std::vector<int32_t>& v, uint64_t& h1, uint64_t& h2) {
        h1 = 1469598103934665603ull;   /* FNV-1a over the token bytes */
        h2 = 0x9e3779b97f4a7c15ull;    /* a second seed, a second multiplier and a second byte step: h2 is not the same function as h1. Proven only by the sample of dspark_park_test.cpp round 6 (no false skip in 4096 prefixes of one length that differ in 1 to 4 tokens). No proof that the pair never collides. */
        for (int32_t t : v) {
            const uint32_t u = static_cast<uint32_t>(t);
            for (int k = 0; k < 4; ++k) { const uint64_t b = (u >> (8 * k)) & 0xffu; h1 ^= b; h1 *= 1099511628211ull; h2 = (h2 ^ (b + 0x100u)) * 0xff51afd7ed558ccdull; }
        }
    }
    void oversize_note(const std::vector<int32_t>& prefix, size_t bytes) {
        uint64_t h1 = 0, h2 = 0;
        prefix_hash(prefix, h1, h2);
        for (const auto& o : oversize_) if (o.n == prefix.size() && o.h1 == h1 && o.h2 == h2) return;
        if (oversize_.size() >= oversize_keep_) oversize_.erase(oversize_.begin());
        oversize_.push_back({prefix.size(), h1, h2, bytes});
    }
    /* True when this exact prefix was measured above the RAM cache before and a file covers it, or no file is on. Then park_current copies nothing.
     * The test reads the measured size of the prefix, never a token count: a smaller state at a larger token count is parked.
     * The token count is compared first: the hash of a long prefix is computed only when an entry has the same count (DSPARK review minor 6). */
    bool oversize_skip(const std::vector<int32_t>& prefix) {
        if (ram_budget_ == 0 || oversize_.empty()) return false;
        bool same_n = false;
        for (const auto& o : oversize_) if (o.n == prefix.size() && o.bytes > ram_budget_) { same_n = true; break; }
        if (!same_n) return false;
        uint64_t h1 = 0, h2 = 0;
        prefix_hash(prefix, h1, h2);
        for (const auto& o : oversize_) {
            if (o.n != prefix.size() || o.h1 != h1 || o.h2 != h2 || o.bytes <= ram_budget_) continue;
            if (disk_on_ && !disk_.covered(prefix, none_)) return false;
            ++oversize_skips_;
            lg("[%s] oversize skip %llu: a conversation of %zu tokens measured %.0f MiB (RAM cache %.0f MiB); %s: no copy off the card\n", tag_,
               static_cast<unsigned long long>(oversize_skips_), prefix.size(), o.bytes / 1048576.0, ram_budget_ / 1048576.0,
               disk_on_ ? "a file has it" : "no disk layer");
            return true;
        }
        return false;
    }
    size_t ram_budget_ = 0, parked_bytes_ = 0;
    std::vector<Oversize> oversize_;   /* the prefixes whose measured state did not fit the RAM cache (oldest first) */
    size_t oversize_keep_ = 64;
    uint64_t oversize_skips_ = 0;
    uint64_t pfx_clock_ = 0;
    bool disk_on_ = false;
    ConvDisk disk_;
    std::vector<Parked> parked_;
    std::vector<ConvPic> none_{};
};

}  // namespace serve
}  // namespace one
}  // namespace strata

#endif  // STRATA_ONE_PARK_HPP
