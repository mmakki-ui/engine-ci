/* core/one_serve_keep.hpp - one/e2 unit KEEP: the prefix, the checkpoint, the park store and the swap of the one serve loop. ASD-STE100.
 * Host code only (C++17). No model name, no PC value, no env read, no engine type. The family is the PORT struct of core/one_family.hpp.
 * Design: desk/qwen4/plan/e1/ONE-PAGE-CORE-DESIGN.md section 2 (parts SERVE and MEMORY) and section 6 (unit KEEP);
 * the ruling desk/qwen4/plan/rulings/ESC-PORT-HOLES.md section 2.5 and open item 4 (the image rows, a swap and a park in the middle of a prompt read).
 *
 * Lifted from the serve header of Inkling2 (inkling2/ink_serve.h at commit bb8cce3; that file stays as it is until unit I-LOOP). Each lifted body keeps its behavior:
 *   Keep::reuse          <- prepare_req, lines 664-746    the prefix decision: the full match, the prompt-end checkpoint, a parked conversation, else a reset
 *   Keep::started        <- lines 750-761                 ckpt_pending and pfx_pending of the new request
 *   Keep::ckpt_save      <- lines 1621-1628               the prompt-end checkpoint (the family save call; S2 sets the prefix when this returns true)
 *   Keep::ckpt_save_inside (no old line)                  the restore point inside the next read step (the optional family call save_inside)
 *   Keep::first_step     <- lines 1093-1122               the first step of a read from position 0: the shared start (PFX) is taken
 *   Keep::read_fed       <- lines 1613-1619               a rung of the shared start at a chunk limit
 *   Keep::pre            <- lines 805-840                 SWAP_MODEL and SWAP_DRAFTER, and the deferred request lines while a swap drains
 *   Keep::idle           <- lines 941-1058                the swap at no active slot (the drain is done)
 *   Keep::at_end         <- lines 1712-1714               the park store stop pass
 *   ParkStore            <- inkling2/ink_one_conv.h       the park store (RAM list and the disk layer of core/one_conv_disk.hpp)
 *
 * The core parts that this file calls (it holds no copy): strata_pfx_common (core/one_prefix.hpp); ConvDisk (core/one_conv_disk.hpp);
 * SessionMem keep_prefix and adopt_prefix and mem_state_from_spec (core/one_session_mem.hpp); the family calls save, restore and slot_reset
 * (core/one_family.hpp); the line writers (core/one_proto.hpp); Slots, Req, Commands (core/one_serve_slots.hpp); the hooks of S2 and the loop
 * (core/one_serve_step.hpp, core/one_serve.hpp).
 *
 * HOW THE HOOKS PLUG IN (the wrap or unit MAIN does it; each call is a hook that exists in S1, S2 or the loop):
 *   commands.hooks.pre = keep.pre;   commands.hooks.reuse = keep.reuse;   commands.hooks.started = keep.started
 *   commands.hooks.busy = [&keep] { return keep.swap_pending(); }   (unit HS-1: with a swap that waits, no wait for a line at no active slot; the swap runs in serve.hooks.idle)
 *   step.hooks.ckpt_save = keep.ckpt_save;   step.hooks.read_fed = keep.read_fed;   step.hooks.poisoned = keep.poisoned
 *   step.hooks.ckpt_save_inside = keep.ckpt_save_inside
 *   serve.hooks.idle = keep.idle(commands);   serve.hooks.at_end = keep.at_end;   the plan hook calls keep.first_step.
 *
 * DECISIONS OF THIS UNIT (the open item 4 of the ruling; each one has a test in engine/tests/one/e2/KEEP.sh):
 *   1. A request with image rows (Req::embed_idx is not empty) reuses nothing, parks nothing, saves no checkpoint and takes no shared start. This is
 *      the old rule (old lines 669, 723, 752, 759: pg.images.empty()). Reason: an image row is a pad token in the token list, so two different
 *      pictures have equal tokens and a token match would give wrong state. The slot is reset. The checkpoint image of the slot is dropped with it.
 *   2. A checkpoint is used only if the slot still holds its rows: the image is valid, its position equals the prefix, and cached_prefix starts with the
 *      prefix. The old loop got this from the reset of the backend (a reset dropped the checkpoint of the backend). Here the slot reset of BCO and of a
 *      non-finite row goes through the family, so the test above gives the same answer without a call into the family.
 *   3. A swap runs only at no active slot (the drain). A slot that is in the middle of a prompt read, with or without image rows, reads to its end first.
 *      A request line that comes while a swap drains is deferred (at most max_defer lines), then it runs after the swap. After a swap NO slot keeps a
 *      prefix, a checkpoint image, a parked conversation or a shared start: all belong to the old drafter or the old model.
 *      HS-1: ONE swap waits at a time (a model swap and a drafter swap exclude each other), the deferred lines are ONE queue, STOP and BSTOP cancel a deferred request,
 *      and a model swap that fails with no roll back leaves the engine with no model (unloaded_): a request gets "ERR engine_unloaded" until a model swap works.
 *   4. The park takes the checkpoint image of a slot that is not active. The stop pass skips an active slot, so a slot in the middle of a read is never parked.
 *   5. The state of a slot that an image request made is never reused by a later request, also not by a text prompt with the same tokens (the pad tokens
 *      of the pictures stand in cached_prefix). The old loop kept no guard for this.
 *
 * What a family must give so that the park works: the park store needs the whole state of a conversation as bytes. A family whose image (the rows of its
 * spec with in_image = 1) is the whole state uses Keep::family_park_port. A family whose KV is paged uses Keep::paged_park_port with the SessionMem
 * block table and host-device block transfer calls (copy_d2h and copy_h2d) plus the non-paged checkpoint image. With no ParkPort the store is off.
 *
 * Not in this file, on purpose: the trace records and the timing of a model swap (the engine call run_model writes them); the request counter and the
 * pf-macro floor (the family gates read_hint and note); the key table of the old switches (the caller gives the data rows in KeepConfig). */
#ifndef STRATA_ONE_SERVE_KEEP_HPP
#define STRATA_ONE_SERVE_KEEP_HPP

#include <algorithm>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "one_conv_disk.hpp"     // ConvDisk, ConvPic: the disk layer of the park store
#include "one_family.hpp"        // strata_family: save, restore, slot_reset
#include "one_park.hpp"          // ParkPort, Parked, ParkConfig, ParkStore (and ParkedState, now_s)
#include "one_prefix.hpp"        // strata_pfx_common
#include "one_proto.hpp"         // emit, line_err
#include "one_serve.hpp"         // kIdleNone, kIdleContinue, kIdleBreak
#include "one_serve_slots.hpp"   // Req, Slots, Commands, now_s
#include "one_serve_step.hpp"    // StepHooks
#include "one_session_mem.hpp"   // SessionMem, mem_state_from_spec

namespace strata {
namespace one {
namespace serve {

/* 1. the park store (ParkPort, Parked, ParkConfig, ParkStore): one_park.hpp */

/* ---------------------------------------------------------------------------------------------------------------------------------------------- */
/* 2. the keeper: the prefix decision, the checkpoint, the shared start and the swap                                                              */
/* ---------------------------------------------------------------------------------------------------------------------------------------------- */

/* The numbers of KEEP. Each one is a data row of the model or the PC (the caller gives it); a value of 0 switches the part off. */
struct KeepConfig {
    int ckpt_min_prompt = 0;   /* a prompt shorter than this saves no checkpoint; 0 = no checkpoint (old line 752: the literal 16) */
    int ckpt_slots = 1;        /* max checkpoints kept per slot (pair.keep.ckpt_slots; absent or <= 1 = single checkpoint; Ruling AL.1 C1) */
    int ckpt_end_skip = 0;     /* 1: no prompt_len save when the prompt_len - 1 save of the request exists (a repeat or a continuation reads one token more; the image copy is saved); 0 = both saves (pair.keep.ckpt_end_skip; CFIX rank 5) */
    int pfx_step = 0;          /* the chunk spacing of the rungs of the shared start; 0 = no fixed rungs (named shared=/pin= still works) */
    int pfx_rungs = 0;         /* the most rungs of one read */
    int pfx_tail = 0;          /* a rung or a shared start is used only if this many prompt tokens stay to read (the tail of strata_pfx_find) */
    int pfx_floor = 0;         /* shortest shared start kept or adopted (pair.keep.pfx_floor; 0 = no floor) */
    int pfx_pin_min = 0;       /* shortest pin=<pos> accepted when shared= is absent (pair.keep.pfx_pin_min; 0 = any positive pin; KEEPREVIEW M3) */
    int pfx_keep_max = 0;      /* max shared starts kept in ParkStore (pair.keep.pfx_keep_max; 0 = off) */
    uint64_t pfx_budget_b = 0; /* host RAM budget in bytes for ParkStore shared starts (pair.keep.pfx_budget_mib; 0 = off) */
    size_t max_defer = 0;      /* the most request lines that wait while a swap drains (the old kMaxDefer of each swap); 0 = a line is refused with "busy" at once */
};

/* The family levers that touch the prefix decision (each one optional). */
struct KeepGates {
    std::function<int(Req&, int reuse)> adjust;             /* Contract G: the gate has state; the core calls it ONE time for each request, in reuse(), with the reuse of the sources of the slot; the core never gives it the length of a shared start (old adl_begin / adl3_begin) */
    std::function<void(Req&, int est_read)> read_hint;     /* old pfm_read_hint (lines 722-743): the tokens that the read will do, before the slot reset */
    std::function<bool(Req&)> pfx_gate;                     /* old line 759: false = this request takes no part in the shared start */
    std::function<void(Req&, const char* how, int reuse)> note;   /* old trace T7 (line 750): how = "ckpt", "full", "parked" or "none" */
};

/* The shared start (the PFX lever): the first n tokens of a slot are kept by a rung, a later prompt takes the longest kept start. */
struct Share {
    std::function<int64_t(int slot, const int32_t* tok, int64_t n)> keep;        /* keep the first n tokens of the slot; returns the tokens kept (0: none) */
    std::function<int64_t(int slot, const int32_t* prompt, size_t np)> adopt;      /* Contract S: empty slot takes longest kept start; > 0 = tokens in slot; 0 = clean "no", slot as before; < 0 = slot state is lost */
    std::function<int64_t(int slot, const int32_t* prompt, size_t np)> adopt_over; /* Contract S: adopt over occupied slot; > 0 = tokens in slot; 0 = clean "no", slot as before; < 0 = slot state is lost */
    std::function<int64_t(int slot, const int32_t* prompt, size_t np)> probe;    /* read-only: longest kept start adopt would take, no state change (0: none) */
    std::function<void(int slot)> reset;                                         /* the slot is reset: its table is empty again */
    std::function<void()> drop;                                                  /* a swap: each kept start belongs to the old drafter or model */
};

/* The calls of the engine for the swap. A call that is not set switches that swap off: its line is "unknown command". */
struct SwapHooks {
    /* Check the line (the paths: proto::parse_swap_cmd; the engine checks no digest, the caller does) before the drain. already_pending: this kind of swap waits already. false: the text goes to "SWAPERR <err>". true: the engine holds the request. */
    std::function<bool(const std::string& line, bool already_pending, std::string& err)> begin_drafter, begin_model;
    /* The swap itself, at no active slot. drain_ms: the time since the request. true: "SWAPOK <text>"; false: "SWAPERR <text>". */
    std::function<bool(double drain_ms, std::string& text)> run_drafter, run_model;
};

class Keep {
public:
    KeepConfig cfg;
    KeepGates gates;
    SwapHooks swap;
    Share share;
    ParkStore park;

    /* out: the lines to the server (the same FILE* as Commands). log: the log lines (NULL: none). */
    Keep(Slots& slots, strata_family* fam, std::FILE* out, std::FILE* log) : slots_(slots), fam_(fam), out_(out), log_(log), ckpt_(static_cast<size_t>(slots.size()), std::vector<Ckpt>(1)), img_(static_cast<size_t>(slots.size()), 0), adopted_in_reuse_(static_cast<size_t>(slots.size()), 0), no_pfx_(static_cast<size_t>(slots.size()), 0) {}

    /* The bytes of the checkpoint image come from the spec rows of the family (the rows with in_image = 1). false: the spec is bad; why says it. */
    bool init(const KeepConfig& c, std::string* why) {
        cfg = c;
        if (cfg.ckpt_slots <= 0) cfg.ckpt_slots = 1;
        if (cfg.ckpt_slots <= 1) {
            for (std::vector<Ckpt>& list : ckpt_) {
                if (list.empty()) list.resize(1);
                else if (list.size() > 1) list.resize(1);
            }
        }
        MemState ms;
        if (!mem_state_from_spec(fam_, &ms, why)) return false;
        image_b_ = ms.image_b;
        return true;
    }
    uint64_t image_bytes() const { return image_b_; }
    /* The image of a checkpoint at the full spec size (the zero tail of a short image). */
    std::vector<uint8_t> full_image(const std::vector<uint8_t>& img) const { std::vector<uint8_t> v = img; if (v.size() < static_cast<size_t>(image_b_)) v.resize(static_cast<size_t>(image_b_), 0); return v; }
    /* Q4SAVE r2 minor 1: one save into an image. fn gets the buffer of the image. Family with image_used: the buffer is a scratch of the full spec size that is NOT zero-filled, and
     * the image keeps only the used bytes (image_used). Other families: the image has the full spec size, zero-filled, as before. true: saved; false: the family declined (out is empty). */
    bool take_image(const std::function<int(void*)>& fn, std::vector<uint8_t>* out) {
        return mem_take_image(fam_, image_b_, fn, out);
    }
    /* The bytes of the checkpoint images that are held in host RAM now (for the STATS line and the tests). */
    uint64_t image_held_bytes() const {
        uint64_t n = 0;
        for (const std::vector<Ckpt>& v : ckpt_) for (const Ckpt& c : v) n += c.image.size();
        return n;
    }
    void set_clock(std::function<double()> clock) { clock_ = clock; }
    /* Reset shared-start bindings before re-wiring a model (SWAP_MODEL, KEEPREVIEW M2). */
    void clear_share() {
        share = Share{};
        concurrent_adopt_ = false;
        paged_share_ = false;
        share_align_ = 1;
        pfx_ladder_slot_ = -1;
        pfx_chosen_ = false;
        pfx_keep_ladder_ = false;
        pfx_collapse_adopt_ = false;
    }

    /* ---- the shared start through the session memory (core/one_session_mem.hpp) ---- */
    /* The rung calls SessionMem::keep_prefix, the take calls adopt_prefix, a reset closes and opens the table of the slot, a swap makes the whole table again. */
    void bind_mem(SessionMem& m, int64_t max_ctx) {
        pfx_ladder_slot_ = -1;
        pfx_chosen_ = false;
        pfx_keep_ladder_ = false;
        pfx_collapse_adopt_ = false;
        concurrent_adopt_ = m.cfg().prefix_on;
        paged_share_ = m.cfg().prefix_on;
        share_align_ = std::max(1, m.cfg().align);
        SessionMem* mp = &m;
        if (m.cfg().prefix_on) {
            share.keep = [this, mp](int slot, const int32_t* tok, int64_t n) { return mp->keep_prefix(slot, tok, n, log_); };
            share.adopt = [this, mp](int slot, const int32_t* prompt, size_t np) { std::string w; return mp->adopt_prefix(slot, prompt, np, log_, &w); };
            share.adopt_over = [this, mp](int slot, const int32_t* prompt, size_t np) { std::string w; return mp->adopt_prefix(slot, prompt, np, log_, &w, true); };
            share.probe = [mp](int slot, const int32_t* prompt, size_t np) { return mp->probe_prefix(slot, prompt, np); };
        } else {
            /* KEEPREVIEW N5: keep prefix callbacks empty when prefix_on == false so limit_take / first_step stay inert. */
            share.keep = {};
            share.adopt = {};
            share.adopt_over = {};
            share.probe = {};
        }
        share.reset = [mp, max_ctx](int slot) { std::string w; mp->close_slot(slot); mp->open_slot(slot, max_ctx, &w); };
        share.drop = [mp, max_ctx]() {
            std::string w;
            const SessionMem::Cfg c = mp->cfg();
            if (!mp->init(c, &w)) return;
            for (int s = 0; s < c.max_slots; ++s) mp->open_slot(s, max_ctx, &w);
        };
    }

    /* ---- C2 form (b): shared starts through ParkStore / ParkPort (independent of park.on(); Ruling AL.1 C2, AN.2 item 4) ---- */
    void bind_park_share(int keep_max, uint64_t budget_b) {
        if (keep_max <= 0 || budget_b == 0) return;
        concurrent_adopt_ = (cfg.pfx_step == 0);
        paged_share_ = false;
        share_align_ = 1;
        pfx_ladder_slot_ = -1;
        pfx_chosen_ = false;
        pfx_keep_ladder_ = false;
        pfx_collapse_adopt_ = false;
        share.keep = [this, keep_max, budget_b](int slot, const int32_t* tok, int64_t n) {
            return park.keep_shared(slot, tok, n, cfg.pfx_floor, keep_max, budget_b, log_, pfx_keep_ladder_);
        };
        share.adopt = [this](int slot, const int32_t* prompt, size_t np) {
            return park.adopt_shared(slot, prompt, np, cfg.pfx_floor, std::max(1, cfg.pfx_tail), log_, pfx_collapse_adopt_);
        };
        share.adopt_over = share.adopt;
        share.probe = [this](int slot, const int32_t* prompt, size_t np) {
            return park.probe_shared(slot, prompt, np, cfg.pfx_floor, std::max(1, cfg.pfx_tail));
        };
        share.reset = [](int) {};
        share.drop = [this]() { park.drop_shared(); pfx_ladder_slot_ = -1; pfx_chosen_ = false; };
    }

    /* ---- the park port of a family whose image is the whole state of a conversation ---- */
    /* The checkpoint image of the slot is the parked state; identity is the family and model part of the layout ("" = no park). */
    ParkPort family_park_port(const std::string& identity) {
        ParkPort p;
        p.can_park = [this, identity]() { return !identity.empty(); };
        p.layout_identity = [this, identity]() { return identity.empty() ? std::string() : identity + "image_b=" + std::to_string(static_cast<unsigned long long>(image_b_)) + ";"; };
        p.park = [this](int slot, int n) -> std::unique_ptr<ParkedState> {
            const Ckpt* c = find_ckpt_at(slot, n);
            if (c == nullptr || !mem_image_valid(fam_, image_b_, c->image)) return nullptr;
            return std::unique_ptr<ParkedState>(new ImageState(full_image(c->image)));   /* the parked bytes keep the full spec size (zero tail): the park file is the same */
        };
        p.from_bytes = [this](const uint8_t* b, size_t n) -> std::unique_ptr<ParkedState> {
            size_t used;
            if (n != image_b_ || !mem_image_size(fam_, image_b_, b, used)) return nullptr;
            return std::unique_ptr<ParkedState>(new ImageState(std::vector<uint8_t>(b, b + n)));
        };
        p.unpark = [this](int slot, int n, ParkedState& st) {
            if (!valid_slot(slot) || n <= 0) return false;
            ImageState* is = dynamic_cast<ImageState*>(&st);
            size_t used;
            if (is == nullptr || is->image.size() != image_b_ || !mem_image_size(fam_, image_b_, is->image.data(), used)) return false;
            if (fam_->restore(fam_, slot, n, is->image.empty() ? nullptr : is->image.data()) != 0) return false;
            std::vector<uint8_t> cp(is->image.begin(), is->image.begin() + used);
            upsert_ckpt(slot, n, std::vector<int32_t>(), std::move(cp), CkptKind::kPromptEnd);
            return true;
        };
        return p;
    }

    using CopyKvToHost = std::function<bool(int block_id, void* host_dst, size_t bytes)>;
    using CopyKvFromHost = std::function<bool(int block_id, const void* host_src, size_t bytes)>;
    /* The card sync of a burst of block copies (unit Q4HOT). It runs ONE time before the copies of a park (the kernels that wrote the blocks are done) and ONE time
     * after the copies of an unpark (the next kernel sees the blocks). The block copies themselves hold no sync. Not set: each copy syncs by itself, as before. */
    using CopyKvSync = std::function<bool()>;

    /* ---- the park port of a paged-KV family (SessionMem block table + host-device KV block copies + non-paged checkpoint image) ---- */
    ParkPort paged_park_port(const std::string& identity, SessionMem& mem, int64_t max_ctx,
                             CopyKvToHost copy_d2h, CopyKvFromHost copy_h2d, CopyKvSync copy_sync = nullptr) {
        const SessionMem::Cfg mc = mem.cfg();
        const int kv_fmt = mc.dev_fmt >= 0 ? mc.dev_fmt : (max_ctx > 0 && strata_kv_trigger(mc.fmt, max_ctx - 1, mc.min_ctx) ? mc.fmt : 0);
        const int align = mc.align;
        const int64_t block_b_i = mem.block_bytes(kv_fmt);
        const uint64_t block_b = block_b_i > 0 ? static_cast<uint64_t>(block_b_i) : 0ull;
        const bool port_ok = !identity.empty() && fam_ != nullptr && fam_->save != nullptr && fam_->restore != nullptr &&
                             fam_->slot_reset != nullptr && max_ctx > 0 && align > 0 && block_b > 0 &&
                             static_cast<bool>(copy_d2h) && static_cast<bool>(copy_h2d);
        SessionMem* mp = &mem;

        ParkPort p;
        p.can_park = [port_ok]() { return port_ok; };
        p.layout_identity = [this, identity, port_ok, align, kv_fmt, block_b]() {
            if (!port_ok) return std::string();
            return identity + "paged_kv=1;align=" + std::to_string(align) +
                   ";fmt=" + std::to_string(kv_fmt) +
                   ";block_b=" + std::to_string(static_cast<unsigned long long>(block_b)) +
                   ";image_b=" + std::to_string(static_cast<unsigned long long>(image_b_)) + ";";
        };
        p.park = [this, mp, port_ok, max_ctx, align, kv_fmt, block_b, copy_d2h, copy_sync](int slot, int n) -> std::unique_ptr<ParkedState> {
            if (!port_ok || slot < 0 || slot >= slots_.size() || n <= 0 || static_cast<int64_t>(n) > max_ctx) return nullptr;
            const Ckpt* c = find_ckpt_at(slot, n);
            if (c == nullptr || !mem_image_valid(fam_, image_b_, c->image)) return nullptr;
            if (!mp->is_open(slot) || mp->slot_fmt(slot) != kv_fmt || mp->len(slot) < n) return nullptr;
            const uint64_t nb = static_cast<uint64_t>((static_cast<int64_t>(n) + align - 1) / align);
            const std::vector<int>& blks = mp->blocks(slot);
            if (blks.size() < static_cast<size_t>(nb)) return nullptr;
            if (nb > (SIZE_MAX - sizeof(PagedKvHdr) - static_cast<size_t>(image_b_)) / static_cast<size_t>(block_b)) return nullptr;
            std::vector<uint8_t> kv_bytes(static_cast<size_t>(nb * block_b));
            if (copy_sync && !copy_sync()) return nullptr;   // one sync for the whole burst
            for (size_t i = 0; i < static_cast<size_t>(nb); ++i) {
                if (blks[i] < 0 || !copy_d2h(blks[i], kv_bytes.data() + i * static_cast<size_t>(block_b), static_cast<size_t>(block_b))) {
                    return nullptr;
                }
            }
            return std::unique_ptr<ParkedState>(new PagedKvState(kv_fmt, align, n, block_b, nb, std::move(kv_bytes), full_image(c->image)));
        };
        p.from_bytes = [this, port_ok, max_ctx, align, kv_fmt, block_b](const uint8_t* b, size_t n) -> std::unique_ptr<ParkedState> {
            if (!port_ok || b == nullptr || n < sizeof(PagedKvHdr)) return nullptr;
            PagedKvHdr h{};
            std::memcpy(&h, b, sizeof(h));
            if (std::memcmp(h.magic, kPagedKvMagic, sizeof(kPagedKvMagic)) != 0 || h.version != 1 || h.reserved != 0) return nullptr;
            if (h.fmt != kv_fmt || h.align != align || h.block_b != block_b || h.state_b != image_b_) return nullptr;
            if (h.n_tok <= 0 || h.n_tok > max_ctx) return nullptr;
            const uint64_t expected_nb = static_cast<uint64_t>((h.n_tok + align - 1) / align);
            if (h.n_blocks != expected_nb) return nullptr;
            if (h.state_b > SIZE_MAX - sizeof(PagedKvHdr)) return nullptr;
            if (h.n_blocks > (SIZE_MAX - sizeof(PagedKvHdr) - static_cast<size_t>(h.state_b)) / static_cast<size_t>(h.block_b)) return nullptr;
            const size_t kv_sz = static_cast<size_t>(h.n_blocks * h.block_b);
            const size_t st_sz = static_cast<size_t>(h.state_b);
            if (n != sizeof(PagedKvHdr) + kv_sz + st_sz) return nullptr;
            const uint8_t* kv_ptr = b + sizeof(PagedKvHdr);
            const uint8_t* st_ptr = kv_ptr + kv_sz;
            size_t used;
            if (paged_kv_hash(kv_ptr, kv_sz, st_ptr, st_sz) != h.payload_hash || !mem_image_size(fam_, image_b_, st_ptr, used)) return nullptr;
            return std::unique_ptr<ParkedState>(new PagedKvState(
                h.fmt, h.align, h.n_tok, h.block_b, h.n_blocks,
                std::vector<uint8_t>(kv_ptr, kv_ptr + kv_sz),
                std::vector<uint8_t>(st_ptr, st_ptr + st_sz)));
        };
        p.unpark = [this, mp, port_ok, max_ctx, align, kv_fmt, block_b, copy_h2d, copy_sync](int slot, int n, ParkedState& st) -> bool {
            if (!port_ok || slot < 0 || slot >= slots_.size() || n <= 0) return false;
            PagedKvState* ps = dynamic_cast<PagedKvState*>(&st);
            if (ps == nullptr || ps->n_tok != n || ps->fmt != kv_fmt || ps->align != align ||
                ps->block_b != block_b || ps->state.size() != static_cast<size_t>(image_b_)) {
                return false;
            }
            const size_t nb = static_cast<size_t>(ps->n_blocks);
            if (ps->kv.size() != nb * static_cast<size_t>(block_b)) return false;
            size_t used;
            if (!mem_image_size(fam_, image_b_, ps->state.data(), used)) return false;
            auto reset_clean = [&]() {
                fam_->slot_reset(fam_, slot);
                std::string cw;
                mp->close_slot(slot);
                (void) mp->open_slot(slot, max_ctx, &cw);
            };
            reset_clean();
            std::string w;
            if (!mp->ensure(slot, n, &w)) { reset_clean(); return false; }
            const std::vector<int>& blks = mp->blocks(slot);
            if (blks.size() < nb) { reset_clean(); return false; }
            for (size_t i = 0; i < nb; ++i) {
                if (blks[i] < 0 || !copy_h2d(blks[i], ps->kv.data() + i * static_cast<size_t>(block_b), static_cast<size_t>(block_b))) {
                    reset_clean();
                    return false;
                }
            }
            if (copy_sync && !copy_sync()) { reset_clean(); return false; }   // one sync after the burst
            if (!mp->set_len(slot, n, &w)) { reset_clean(); return false; }
            if (fam_->restore(fam_, slot, n, ps->state.empty() ? nullptr : ps->state.data()) != 0) {
                reset_clean();
                return false;
            }
            std::vector<uint8_t> st_cp(ps->state.begin(), ps->state.begin() + used);
            upsert_ckpt(slot, n, std::vector<int32_t>(), std::move(st_cp), CkptKind::kPromptEnd);
            return true;
        };
        return p;
    }

    /* ---- the hooks of the intake (S1) ---- */

    /* Old lines 805-840. A line that belongs to the swap or a request line that waits for a drain. True: the line is taken.
     * One swap at a time (HS-1): while one waits, a swap of the other kind gets "SWAPERR swap_already_pending" and its hook is not asked. A request line that waits is kept in ONE queue,
     * in the order of arrival. STOP and BSTOP come here from Commands::handle when they found no running request: they cancel a line that waits (cancel_held).
     * No model (unloaded_: the swap and its roll back failed): a request line gets "ERR engine_unloaded", a drafter swap is refused, a model swap is the way back. */
    bool pre(const std::string& line) {
        if (swap.begin_model && line.rfind("SWAP_MODEL ", 0) == 0) return begin(SwapKind::kModel, line);
        if (swap.begin_drafter && line.rfind("SWAP_DRAFTER ", 0) == 0) return begin(SwapKind::kDrafter, line);
        if (is_request_line(line)) {
            if (unloaded_) { emit_line(proto::line_err("engine_unloaded")); return true; }
            if (swap_kind_ == SwapKind::kNone) return false;
            defer(line);
            return true;
        }
        if (swap_kind_ != SwapKind::kNone && (line == "STOP" || line.rfind("BSTOP ", 0) == 0)) return cancel_held(line);
        return false;
    }

    /* Old prepare_req lines 664-746: the count of prompt tokens that the slot holds already. It resets the slot itself when it returns 0. */
    int reuse(Req& rq) {
        const int slot = rq.slot;
        if (!valid_slot(slot)) return 0;
        int r = 0;
        int shared_match = 0;
        bool parked_done = false;
        bool slot_parked = false;
        adopted_in_reuse_[static_cast<size_t>(slot)] = 0;
        no_pfx_[static_cast<size_t>(slot)] = 0;
        bool adopt_lost = false;
        const char* how = "none";
        if (rq.embed_idx.empty()) {   /* text only: an image row is a pad token, a token match would give wrong state (decision 1) */
            int full_match = 0;
            if (!img_[static_cast<size_t>(slot)] && !rq.cached_prefix.empty() && static_cast<int>(rq.cached_prefix.size()) < rq.prompt_len) {   /* decision 5: the state of an image request is never reused */
                const int clen = static_cast<int>(rq.cached_prefix.size());
                if (static_cast<int>(strata_pfx_common(rq.cached_prefix.data(), rq.cached_prefix.size(), rq.prompt_ids.data(), rq.prompt_ids.size())) == clen) full_match = clen;
            }
            int ckpt_match = 0;
            std::vector<std::pair<int, size_t>> ckpt_cands;
            if (max_ckpt_slots() <= 1) {
                if (!rq.prompt_ckpt_prefix.empty() && static_cast<int>(rq.prompt_ckpt_prefix.size()) < rq.prompt_len && ckpt_usable(rq)) {
                    const int plen = static_cast<int>(rq.prompt_ckpt_prefix.size());
                    if (static_cast<int>(strata_pfx_common(rq.prompt_ckpt_prefix.data(), rq.prompt_ckpt_prefix.size(), rq.prompt_ids.data(), rq.prompt_ids.size())) == plen) {
                        ckpt_match = plen;
                        ckpt_cands.push_back({plen, 0});
                    }
                }
            } else if (!rq.prompt_ckpt_prefix.empty()) {
                const std::vector<Ckpt>& list = ckpt_[static_cast<size_t>(slot)];
                for (size_t i = 0; i < list.size(); ++i) {
                    const Ckpt& c = list[i];
                    if (c.pos <= 0 || c.pos >= rq.prompt_len) continue;
                    if (!ckpt_usable_entry(rq, c)) continue;
                    if (static_cast<int>(strata_pfx_common(c.prefix.data(), c.prefix.size(), rq.prompt_ids.data(), rq.prompt_ids.size())) == c.pos) {
                        ckpt_cands.push_back({c.pos, i});
                    }
                }
                std::sort(ckpt_cands.begin(), ckpt_cands.end(), [](const std::pair<int, size_t>& a, const std::pair<int, size_t>& b) { return a.first > b.first; });
                if (!ckpt_cands.empty()) ckpt_match = ckpt_cands.front().first;
            }
            /* Ruling AL.1 / KEEPREVIEW H1 / Contract G: when no stateful gate is bound, compare kept shared starts against slot text, slot checkpoints, and parked conversations. */
            if (!gates.adjust && share.adopt && share.probe && (!gates.pfx_gate || gates.pfx_gate(rq)) &&
                (concurrent_adopt_ || slots_.count_active() <= 1)) {
                const int64_t sp = share.probe(slot, rq.prompt_ids.data(), rq.prompt_ids.size());
                if (sp > 0 && sp < rq.prompt_len) shared_match = static_cast<int>(sp);
            }
            const int best_local = std::max(full_match, ckpt_match);
            const int best_non_park = std::max(best_local, shared_match);
            /* A parked conversation (RAM, else a file) that this prompt starts with, longer than what the slot or shared starts offer, comes back; the slot's own conversation is
             * parked first when this request is about to overwrite or rewind it. Store off: nothing here runs. */
            if (park.on()) {
                Parked taken;
                int pl = 0;
                if (park.find(slot, rq.prompt_ids, best_non_park, taken, pl)) {
                    park_slot(slot, rq);   /* the slot's own conversation changes places with the parked one */
                    slot_parked = true;
                    parked_done = true;
                    if (park.unpark(slot, pl, taken)) {
                        r = pl;
                        how = "parked";
                        rq.cached_prefix = taken.prefix;
                        rq.prompt_ckpt_prefix = taken.prefix;         /* the checkpoint came back with it: the next request can use it again */
                        if (max_ckpt_slots() > 1) ckpt_[static_cast<size_t>(slot)].clear();
                        Ckpt* existing = find_ckpt_at(slot, pl);
                        if (existing != nullptr) {
                            existing->prefix = taken.prefix;
                        } else if (fam_->save != nullptr && image_b_ > 0) {
                            std::vector<uint8_t> img;
                            if (take_image([&](void* b) { return fam_->save(fam_, slot, pl, b); }, &img)) {
                                upsert_ckpt(slot, pl, taken.prefix, std::move(img), CkptKind::kPromptEnd);
                            }
                        }
                        if (log_ != nullptr) std::fprintf(log_, "[one-serve] slot %d: parked conversation of %d tokens put back (%zu parked, %.0f MiB)\n", slot, pl, park.parked_count(), park.parked_bytes() / 1048576.0);
                    } else {
                        reset_slot(rq);                               /* the state may be half written: read from the start */
                        if (log_ != nullptr) std::fprintf(log_, "[one-serve] slot %d: the parked conversation of %d tokens could not be put back\n", slot, pl);
                    }
                } else if (shared_match > best_local || (full_match == 0 && (ckpt_match == 0 || (park.park_full_prefix() && !rq.cached_prefix.empty() && rq.cached_prefix.size() > static_cast<size_t>(ckpt_match))))) {
                    park_slot(slot, rq);
                    slot_parked = true;
                }
            }
            bool adopted_here = false;
            if (!parked_done && shared_match > best_local && best_local > 0 && share.adopt_over) {
                /* Contract S: > 0 tokens in slot; 0 clean no (fall through to best_local); < 0 slot state lost (reset and read from 0). */
                const bool had_ladder = !paged_share_ && cfg.pfx_step > 0 && !(rq.shared > 0 || rq.pin > 0) && park.has_ladder();
                pfx_collapse_adopt_ = had_ladder && !pfx_chosen_;
                const int64_t an = share.adopt_over(slot, rq.prompt_ids.data(), rq.prompt_ids.size());
                pfx_collapse_adopt_ = false;
                if (an > 0 && had_ladder && !park.has_ladder()) {
                    pfx_chosen_ = true;
                    pfx_ladder_slot_ = -1;
                }
                if (an < 0) {
                    reset_slot(rq);
                    r = 0;
                    no_pfx_[static_cast<size_t>(slot)] = 1;
                    adopt_lost = true;
                    if (log_ != nullptr) std::fprintf(log_, "[one-serve] slot %d: shared start adopt failed; slot reset, reading from 0\n", slot);
                } else if (an > 0 && an < rq.prompt_len && static_cast<size_t>(an) <= rq.prompt_ids.size()) {
                    r = static_cast<int>(an);
                    rq.cached_prefix.assign(rq.prompt_ids.begin(), rq.prompt_ids.begin() + static_cast<std::ptrdiff_t>(r));
                    rq.prompt_ckpt_prefix = rq.cached_prefix;
                    if (max_ckpt_slots() > 1) {
                        ckpt_[static_cast<size_t>(slot)].clear();
                        if (fam_->save != nullptr) {
                            std::vector<uint8_t> img;
                            if (take_image([&](void* b) { return fam_->save(fam_, slot, r, b); }, &img)) {
                                upsert_ckpt(slot, r, rq.cached_prefix, std::move(img), CkptKind::kShared);
                            }
                        }
                    }
                    adopted_in_reuse_[static_cast<size_t>(slot)] = r;
                    how = "shared";
                    adopted_here = true;
                }
            }
            if (parked_done || adopted_here || adopt_lost) {
                /* decided above */
            } else if (shared_match > best_local && best_local == 0) {
                /* Empty/mismatched slot with a kept shared start: reset slot (below) so first_step adopts shared_match cleanly after slot bind. */
                r = 0;
            } else if (full_match > 0 && full_match >= ckpt_match) {
                r = full_match;
                how = "full";
            } else if (!ckpt_cands.empty()) {
                for (const std::pair<int, size_t>& cand : ckpt_cands) {
                    if (cand.first <= full_match) break;
                    if (restore_ckpt_entry(rq, cand.second, cand.first)) {
                        r = cand.first;
                        const std::vector<int32_t> restored_pfx = (max_ckpt_slots() <= 1) ? rq.prompt_ckpt_prefix : ckpt_[static_cast<size_t>(slot)][cand.second].prefix;
                        rq.cached_prefix = restored_pfx;
                        rq.prompt_ckpt_prefix = restored_pfx;
                        if (max_ckpt_slots() > 1) prune_ckpts_after(slot, r);
                        how = "ckpt";
                        break;
                    }
                }
                if (r == 0 && full_match > 0) {
                    r = full_match;
                    how = "full";
                }
            }
        }
        const int r_before_adj = r;
        if (gates.adjust) {
            r = gates.adjust(rq, r);   /* Contract G: called once per request, with slot-source reuse only */
            if (r != r_before_adj) no_pfx_[static_cast<size_t>(slot)] = 1;
        }
        if (r < 0 || static_cast<size_t>(r) > rq.prompt_ids.size()) r = 0;
        if (r == 0) {
            /* KEEPREVIEW N1: if gates.adjust forced a live conversation to 0, park it BEFORE reset_slot destroys it. */
            if (r_before_adj > 0 && park.on() && !parked_done && !slot_parked) {
                park_slot(slot, rq);
                slot_parked = true;
            }
            if (gates.read_hint) gates.read_hint(rq, rq.embed_idx.empty() ? rq.prompt_len : 0);
            if (!adopt_lost) reset_slot(rq);
            how = "none";
        }
        if (gates.note) gates.note(rq, how, r);
        return r;
    }

    /* Validate request restore-point keys against active KeepConfig data rows before admit (Ruling AN.1, KEEPREVIEW M3: no silent drop). */
    bool accept_keys(const Req& rq, std::string& err) const {
        if (rq.shared == 0 && rq.pin > 0 && cfg.pfx_pin_min > 0 && rq.pin < cfg.pfx_pin_min) {
            err = "bad pin: below pair.keep.pfx_pin_min (" + std::to_string(cfg.pfx_pin_min) + ")";
            return false;
        }
        return true;
    }

    /* Old lines 750-761: the request starts to read at position `reuse`. */
    void started(Req& rq, int reuse) {
        if (!valid_slot(rq.slot)) return;
        if (pfx_ladder_slot_ == rq.slot) pfx_ladder_slot_ = -1;
        const bool text = rq.embed_idx.empty();
        rq.ckpt_at = 0;
        rq.ckpt_marks.clear();
        rq.ckpt_shared = 0;
        if (text) {
            int named_sh = 0;
            if (rq.shared > 0) {
                named_sh = rq.shared;
            } else if (rq.pin > 0) {
                if (cfg.pfx_pin_min > 0 && rq.pin < cfg.pfx_pin_min) {
                    if (log_ != nullptr) std::fprintf(log_, "[one-serve] ERR pin=%d refused (below pair.keep.pfx_pin_min=%d)\n", rq.pin, cfg.pfx_pin_min);
                } else {
                    named_sh = rq.pin;
                }
            }
            if (named_sh > 0 && named_sh < rq.prompt_len) rq.ckpt_shared = named_sh;
            auto add_mark = [&](int p) {
                if (p > reuse && p < rq.prompt_len - 1) rq.ckpt_marks.push_back(p);
            };
            for (int m : rq.marks) add_mark(m);
            add_mark(rq.tail);
            if (max_ckpt_slots() > 1 && rq.ckpt_shared > 0) add_mark(rq.ckpt_shared);
            std::sort(rq.ckpt_marks.begin(), rq.ckpt_marks.end());
            rq.ckpt_marks.erase(std::unique(rq.ckpt_marks.begin(), rq.ckpt_marks.end()), rq.ckpt_marks.end());
            /* Cancel-mid-read protection (AN.2 item 5; ds4_main.cpp:1693): keep a checkpoint at `reuse` before the new read appends past it. */
            if (max_ckpt_slots() > 1 && ckpt_enabled() && reuse >= cfg.ckpt_min_prompt && reuse < rq.prompt_len &&
                static_cast<size_t>(reuse) <= rq.prompt_ids.size() &&
                find_ckpt_at(rq.slot, reuse) == nullptr && fam_->save != nullptr) {
                std::vector<uint8_t> img;
                if (take_image([&](void* b) { return fam_->save(fam_, rq.slot, reuse, b); }, &img)) {
                    std::vector<int32_t> pfx(rq.prompt_ids.begin(), rq.prompt_ids.begin() + static_cast<std::ptrdiff_t>(reuse));
                    const CkptKind kind = (reuse == rq.ckpt_shared) ? CkptKind::kShared : CkptKind::kPromptEnd;
                    upsert_ckpt(rq.slot, reuse, pfx, std::move(img), kind);
                    if (rq.prompt_ckpt_prefix.empty()) rq.prompt_ckpt_prefix = std::move(pfx);
                }
            }
        }
        arm_ckpts(rq, reuse);
        const bool no_pfx = no_pfx_[static_cast<size_t>(rq.slot)] != 0;
        no_pfx_[static_cast<size_t>(rq.slot)] = 0;
        rq.pfx_pending = !no_pfx && static_cast<bool>(share.adopt) && (cfg.pfx_step > 0 || rq.ckpt_shared > 0 || park.has_shared() || static_cast<bool>(share.probe)) && reuse == 0 && text && (!gates.pfx_gate || gates.pfx_gate(rq));
        rq.pfx_tokens = (reuse > 0 && adopted_in_reuse_[static_cast<size_t>(rq.slot)] == reuse) ? reuse : 0;
        adopted_in_reuse_[static_cast<size_t>(rq.slot)] = 0;
        img_[static_cast<size_t>(rq.slot)] = text ? 0 : 1;
    }

    /* ---- the hooks of the step (S2) ---- */

    /* Old lines 1621-1628: save the checkpoint of the slot at prefill_pos (the prompt end, or ckpt_at). true: saved (S2 then keeps the prefix). */
    bool ckpt_save(Req& rq) {
        if (!valid_slot(rq.slot)) return false;
        if (!ckpt_enabled() && rq.ckpt_at <= 0) return false;
        const int pos = rq.prefill_pos;
        if (pos <= 0 || static_cast<size_t>(pos) > rq.prompt_ids.size()) return false;
        if (max_ckpt_slots() <= 1) {
            std::vector<Ckpt>& list = ckpt_[static_cast<size_t>(rq.slot)];
            if (list.empty()) list.resize(1);
            Ckpt& c = list[0];
            c.valid = false;
            if (!take_image([&](void* b) { return fam_->save(fam_, rq.slot, pos, b); }, &c.image)) {
                /* the family declines the image (-1) for this slot now: no checkpoint (the next request asks again, as MemImages does) */
                c.image.clear();
                return false;
            }
            c.pos = pos;
            c.prefix.assign(rq.prompt_ids.begin(), rq.prompt_ids.begin() + static_cast<std::ptrdiff_t>(pos));
            c.kind = (pos == rq.ckpt_shared) ? CkptKind::kShared : (rq.ckpt_at > 0 ? CkptKind::kMark : CkptKind::kPromptEnd);
            c.stamp = ++ckpt_stamp_;
            c.valid = true;
            return true;
        }
        std::vector<uint8_t> img;
        const bool ok = take_image([&](void* b) { return fam_->save(fam_, rq.slot, pos, b); }, &img);
        if (ok) {
            std::vector<int32_t> pfx(rq.prompt_ids.begin(), rq.prompt_ids.begin() + static_cast<std::ptrdiff_t>(pos));
            const CkptKind kind = (pos == rq.ckpt_shared) ? CkptKind::kShared : (rq.ckpt_at > 0 ? CkptKind::kMark : CkptKind::kPromptEnd);
            upsert_ckpt(rq.slot, pos, pfx, std::move(img), kind);
        }
        rq.ckpt_marks.erase(std::remove_if(rq.ckpt_marks.begin(), rq.ckpt_marks.end(), [pos](int p) { return p <= pos; }), rq.ckpt_marks.end());
        if (!rq.ckpt_marks.empty()) {
            rq.ckpt_at = rq.ckpt_marks.front();
            rq.ckpt_pending = true;
        } else if (ckpt_enabled() && rq.embed_idx.empty() && rq.prompt_len >= cfg.ckpt_min_prompt && pos < rq.prompt_len - 1) {
            rq.ckpt_at = 0;
            rq.ckpt_pending = true;
        } else {
            rq.ckpt_at = 0;
        }
        return ok;
    }

    /* The restore point (ckpt_at) INSIDE the next read step of n rows from prefill_pos (ESC-DS-RESTORE): the same checkpoint store as ckpt_save, filled by the family call save_inside
     * before the step. true: the family keeps the state of ckpt_at on the way (S2 then reads to the prompt end). false: it declines, or has no call (S2 stops the read at ckpt_at). */
    bool ckpt_save_inside(Req& rq, int n) {
        if (!valid_slot(rq.slot)) return false;
        const int ck_at = rq.ckpt_at > 0 ? rq.ckpt_at : rq.prompt_len - 1;
        if (fam_->save_inside == nullptr || ck_at <= 0 || static_cast<size_t>(ck_at) > rq.prompt_ids.size()) return false;
        if (max_ckpt_slots() <= 1) {
            std::vector<Ckpt>& list = ckpt_[static_cast<size_t>(rq.slot)];
            if (list.empty()) list.resize(1);
            Ckpt& c = list[0];
            c.valid = false;
            if (!take_image([&](void* b) { return fam_->save_inside(fam_, rq.slot, rq.prefill_pos, n, ck_at, b); }, &c.image)) {
                c.image.clear();
                return false;
            }
            c.pos = ck_at;
            c.prefix.assign(rq.prompt_ids.begin(), rq.prompt_ids.begin() + static_cast<std::ptrdiff_t>(ck_at));
            c.kind = (ck_at == rq.ckpt_shared) ? CkptKind::kShared : (rq.ckpt_at > 0 ? CkptKind::kMark : CkptKind::kPromptEnd);
            c.stamp = ++ckpt_stamp_;
            c.valid = true;
            return true;
        }
        if (rq.prefill_pos < 0 || n <= 0) return false;
        const int64_t end_pos = static_cast<int64_t>(rq.prefill_pos) + static_cast<int64_t>(n);
        const bool want_end = ckpt_enabled() && rq.prompt_len >= cfg.ckpt_min_prompt && rq.prefill_pos < rq.prompt_len - 1 &&
                              end_pos == static_cast<int64_t>(rq.prompt_len) && static_cast<size_t>(rq.prompt_len - 1) <= rq.prompt_ids.size();
        auto save_one = [&](int pos, CkptKind kind) -> bool {
            std::vector<uint8_t> img;
            if (!take_image([&](void* b) { return fam_->save_inside(fam_, rq.slot, rq.prefill_pos, n, pos, b); }, &img)) return false;
            std::vector<int32_t> pfx(rq.prompt_ids.begin(), rq.prompt_ids.begin() + static_cast<std::ptrdiff_t>(pos));
            upsert_ckpt(rq.slot, pos, pfx, std::move(img), kind);
            return true;
        };
        /* CD-1: try the primary mark first so a decline returns false before any secondary mark mutates family save_inside state or ckpt_[]. */
        const bool primary_is_mark = (rq.ckpt_at > 0 && rq.ckpt_at > rq.prefill_pos &&
                                      static_cast<int64_t>(rq.ckpt_at) < end_pos && static_cast<size_t>(rq.ckpt_at) <= rq.prompt_ids.size());
        if (primary_is_mark) {
            const CkptKind kind = (rq.ckpt_at == rq.ckpt_shared) ? CkptKind::kShared : (rq.ckpt_at == rq.prompt_len - 1 ? CkptKind::kPromptEnd : CkptKind::kMark);
            if (!save_one(rq.ckpt_at, kind)) return false;
        } else if (rq.ckpt_at == 0 && want_end) {
            if (!save_one(rq.prompt_len - 1, CkptKind::kPromptEnd)) return false;
        }
        for (int m_pos : rq.ckpt_marks) {
            if (m_pos == rq.ckpt_at) continue;
            if (m_pos <= rq.prefill_pos) {
                if (log_ != nullptr) {
                    std::fprintf(log_, "[one-serve] note: slot %d skipped past mark %d (prefill_pos=%d)\n", rq.slot, m_pos, rq.prefill_pos);
                }
                continue;
            }
            if (static_cast<int64_t>(m_pos) >= end_pos - 1 || static_cast<size_t>(m_pos) > rq.prompt_ids.size()) continue;
            (void) save_one(m_pos, m_pos == rq.ckpt_shared ? CkptKind::kShared : CkptKind::kMark);
        }
        if (want_end && rq.ckpt_at > 0 && rq.ckpt_at != rq.prompt_len - 1) {
            (void) save_one(rq.prompt_len - 1, CkptKind::kPromptEnd);
        }
        /* CD-3: erase only marks strictly before end_pos so future multi-chunk marks survive and re-arm ckpt_at. */
        rq.ckpt_marks.erase(std::remove_if(rq.ckpt_marks.begin(), rq.ckpt_marks.end(),
                                           [end_pos](int p) { return static_cast<int64_t>(p) < end_pos; }),
                            rq.ckpt_marks.end());
        if (!rq.ckpt_marks.empty()) {
            rq.ckpt_at = rq.ckpt_marks.front();
            rq.ckpt_pending = true;
        }
        return true;
    }

    /* Stops a single-slot non-continuation prefill read at the exact named shared start (for families without save_inside; KEEPREVIEW N2) or next kept-start rung (`pfx_step` multiple), without splitting continuation turns (KEEPREVIEW M1, M4). */
    int limit_take(const Req& rq, int take, int n_active) const {
        if (!share.keep || !rq.embed_idx.empty() || n_active != 1) return take;
        if (rq.prefill_pos < 0 || take <= 0) return take;
        const int64_t pos = static_cast<int64_t>(rq.prefill_pos);
        if (rq.ckpt_shared > 0) {
            if (fam_ != nullptr && fam_->save_inside == nullptr && rq.reused_tokens == 0) {
                const int64_t target = named_share_pos(rq);
                const int64_t tl = static_cast<int64_t>(std::max(1, cfg.pfx_tail));
                if (target > 0 && target >= static_cast<int64_t>(std::max(0, cfg.pfx_floor)) &&
                    target + tl <= static_cast<int64_t>(rq.prompt_len) &&
                    pos < target && pos + static_cast<int64_t>(take) > target) {
                    return static_cast<int>(target - pos);
                }
            }
            return take;
        }
        /* For host-image ParkPort shared-start keep (!paged_share_), rungs are saved only on a fresh request with no reuse at all (rq.pfx_tokens == 0 && rq.reused_tokens == 0) belonging to the single active ladder candidate (pfx_ladder_slot_ == rq.slot); taking a shared start or checkpoint stops further rung saves (ESC-g2id3-speed-reserve-0812 Fix A, DIAG-N4-CUT8-KEEP-r0 Fault A). For paged KV (paged_share_), keeping a rung only pins shared block refcounts, so rungs still keep even after short checkpoint reuse. */
        if (cfg.pfx_step <= 0 || (!paged_share_ && (rq.pfx_tokens != 0 || rq.reused_tokens != 0 || pfx_ladder_slot_ != rq.slot))) return take;
        const int64_t step = static_cast<int64_t>(cfg.pfx_step);
        const int64_t next = (pos / step + 1) * step;
        const int64_t tail = static_cast<int64_t>(std::max(0, cfg.pfx_tail));
        if (next / step <= static_cast<int64_t>(cfg.pfx_rungs) &&
            next + tail <= static_cast<int64_t>(rq.prompt_len) &&
            pos + static_cast<int64_t>(take) > next) {
            return static_cast<int>(next - pos);
        }
        return take;
    }

    /* A rung of the shared start (old lines 1613-1619), named shared start (C3), and multi-slot prompt-end checkpoint (C1).
     * KEEPREVIEW H6: snapshot shared starts BEFORE fam_->save(prompt_len) so a bounded family mark table does not evict ckpt_shared first.
     * KEEPREVIEW N2: for named shared=/pin=, only snapshot when prefill_pos == target or an interior restore mark exists at target (never snapshot live state from a later position). */
    void read_fed(Req& rq, int fed, int n_active) {
        if (share.keep && rq.embed_idx.empty()) {
            /* C3: named shared start (shared=<pos> or pin=<pos>) kept when read reaches or crosses it from position 0. */
            if (rq.ckpt_shared > 0) {
                const int64_t sh = named_share_pos(rq);
                const int64_t tl = static_cast<int64_t>(std::max(1, cfg.pfx_tail));
                const int64_t pos = static_cast<int64_t>(rq.prefill_pos);
                const bool at_exact = (pos == sh);
                const bool has_mark = (fam_ != nullptr && fam_->save_inside != nullptr && sh > 0 && sh <= INT_MAX &&
                                       find_ckpt_at(rq.slot, static_cast<int>(sh)) != nullptr);
                if (sh > 0 && rq.reused_tokens == 0 && pos >= sh && pos - static_cast<int64_t>(fed) < sh &&
                    sh + tl <= static_cast<int64_t>(rq.prompt_len) &&
                    static_cast<size_t>(sh) <= rq.prompt_ids.size() &&
                    (at_exact || has_mark)) {
                    share.keep(rq.slot, rq.prompt_ids.data(), sh);
                }
            } else if (cfg.pfx_step > 0 && n_active == 1 && (paged_share_ || (rq.pfx_tokens == 0 && rq.reused_tokens == 0 && pfx_ladder_slot_ == rq.slot))) {
                const int64_t pos = static_cast<int64_t>(rq.prefill_pos);
                const int64_t step = static_cast<int64_t>(cfg.pfx_step);
                const int64_t tl = static_cast<int64_t>(std::max(0, cfg.pfx_tail));
                if (pos > 0 && pos % step == 0 && pos / step <= static_cast<int64_t>(cfg.pfx_rungs) &&
                    pos + tl <= static_cast<int64_t>(rq.prompt_len) &&
                    static_cast<size_t>(pos) <= rq.prompt_ids.size()) {
                    pfx_keep_ladder_ = !paged_share_;
                    share.keep(rq.slot, rq.prompt_ids.data(), pos);
                    pfx_keep_ladder_ = false;
                }
            }
        }
        if (max_ckpt_slots() > 1 && rq.prefill_pos == rq.prompt_len && rq.embed_idx.empty() &&
            ckpt_enabled() && rq.prompt_len >= cfg.ckpt_min_prompt && fam_->save != nullptr &&
            !(cfg.ckpt_end_skip != 0 && has_prev_ckpt(rq))) {
            std::vector<uint8_t> img;
            if (take_image([&](void* b) { return fam_->save(fam_, rq.slot, rq.prompt_len, b); }, &img)) {
                upsert_ckpt(rq.slot, rq.prompt_len, rq.prompt_ids, std::move(img), CkptKind::kPromptEnd);
                rq.prompt_ckpt_prefix = rq.prompt_ids;
                rq.ckpt_pending = false;
                rq.ckpt_marks.clear();
            }
        }
    }

    /* A non-finite row poisoned the slot: the checkpoint of its state is not to be trusted. Without its prefix an image is never used. */
    void poisoned(Req& rq) { rq.prompt_ckpt_prefix.clear(); }

    /* ---- the hooks of the loop ---- */

    /* Old lines 1093-1122: the first step of a read from position 0, when this slot alone runs. Call it from the plan hook. */
    void first_step(Slots& slots, int n_active, int sole) {
        if (pfx_ladder_slot_ >= 0 && (pfx_ladder_slot_ >= slots.size() || !slots[pfx_ladder_slot_].active)) {
            pfx_ladder_slot_ = -1;
        }
        if (!share.adopt) return;
        if (!concurrent_adopt_ && (n_active != 1 || sole < 0)) return;
        for (int s = 0; s < slots.size(); ++s) {
            if (!concurrent_adopt_ && s != sole) continue;
            Req& rq = slots[s];
            if (!rq.active || !rq.pfx_pending) continue;
            rq.pfx_pending = false;
            if (rq.prefill_pos != 0 || rq.reused_tokens != 0 || !rq.embed_idx.empty()) continue;
            const bool auto_park_ladder = !paged_share_ && cfg.pfx_step > 0 && rq.ckpt_shared == 0;
            const bool had_ladder = auto_park_ladder && park.has_ladder();
            pfx_collapse_adopt_ = had_ladder && !pfx_chosen_;
            const int64_t n = share.adopt(rq.slot, rq.prompt_ids.data(), rq.prompt_ids.size());
            pfx_collapse_adopt_ = false;
            if (n < 0) {
                reset_slot(rq);
                continue;
            }
            if (n == 0 && auto_park_ladder && !pfx_chosen_ && !park.has_ladder() && pfx_ladder_slot_ < 0) {
                pfx_ladder_slot_ = rq.slot;
                continue;
            }
            if (n > 0 && n <= rq.prompt_len && static_cast<size_t>(n) <= rq.prompt_ids.size()) {
                if (had_ladder && !park.has_ladder()) {
                    pfx_chosen_ = true;
                    pfx_ladder_slot_ = -1;
                }
                const int n_pos = static_cast<int>(n);
                rq.cached_prefix.assign(rq.prompt_ids.begin(), rq.prompt_ids.begin() + static_cast<std::ptrdiff_t>(n));   /* the slot holds the positions [0, n) */
                rq.prefill_pos = n_pos;
                rq.cur_pos = n_pos;
                rq.pfx_tokens = n_pos;
                rq.reused_tokens = n_pos;
                if (max_ckpt_slots() > 1 && fam_->save != nullptr && find_ckpt_at(rq.slot, n_pos) == nullptr) {
                    std::vector<uint8_t> img;
                    if (take_image([&](void* b) { return fam_->save(fam_, rq.slot, n_pos, b); }, &img)) {
                        upsert_ckpt(rq.slot, n_pos, rq.cached_prefix, std::move(img), CkptKind::kShared);
                        rq.prompt_ckpt_prefix = rq.cached_prefix;
                    }
                }
                /* KEEPREVIEW H2: prune ckpt_marks <= n_pos and advance ckpt_at / ckpt_pending so tail= and prompt-end checkpoints still save. */
                arm_ckpts(rq, n_pos);
                /* RESUME-FIX: the server reads RESUME as the prompt tokens that are not read again (server.py:939, :2893-2895) and the DONE line reports
                 * reused_tokens (one_serve_slots.hpp:499, one_serve_step.hpp:226): both must say n. prepare() sent no RESUME (its reuse was 0: pfx_pending is
                 * set only then, started() above), so this is the one RESUME of the request, before its first PP and T line (the plan hook runs before the pass). */
                emit_line(proto::line_resume(rq.reused_tokens));
            }
        }
    }

    /* Old lines 941-1058: no active slot. Run a swap that waits. kIdleContinue: a swap ran (go to the loop top). kIdleBreak: QUIT came with the swap (it does not run) or during the replay. kIdleNone: nothing waits. */
    int idle(Commands& cmds) {
        if (swap_kind_ == SwapKind::kNone) return kIdleNone;
        if (cmds.quit_requested()) { quit_swap(); return kIdleBreak; }   /* QUIT came with the swap: the old model stays, no load for a process that ends */
        const bool model = swap_kind_ == SwapKind::kModel;
        const double drain_ms = now_ms() - t_swap_ms_;
        swap_kind_ = SwapKind::kNone;   /* the swap is taken: Commands::pump waits for a line again (hooks.busy is false) */
        if (!model) for (int s = 0; s < slots_.size(); ++s) fam_->slot_reset(fam_, s);   /* the drafter state of each slot is old */
        forget_all(model ? "model swap" : "drafter swap");   /* a model swap: the engine call frees the model, opens the new file and makes the slots again; it rolls back on a fault */
        std::string text;
        const std::function<bool(double, std::string&)>& run = model ? swap.run_model : swap.run_drafter;
        const bool ok = run ? run(drain_ms, text) : false;
        if (ok && model) unloaded_ = false;   /* a model is loaded again (the engine call sets unloaded_ when its roll back failed) */
        /* Only a valid post-swap layout can park. Restore the final port before
         * replay, including when the drafter handler kept the previous drafter. */
        const bool valid_spec = !unloaded_ && refresh_spec();
        if (!model && valid_spec) park.restart_drafter();
        emit_line(ok ? proto::line_swapok(text) : proto::line_swaperr(text));
        /* swap_kind_ (cleared above) and unloaded_ (set above) are final BEFORE the lines that wait replay: a replayed request line then runs (or gets ERR engine_unloaded) and is not held again. */
        std::deque<std::string> replay;
        replay.swap(defer_q_);
        for (const std::string& dl : replay) {
            if (cmds.quit_requested()) break;
            cmds.handle(dl);
        }
        return cmds.quit_requested() ? kIdleBreak : kIdleContinue;
    }

    /* Old lines 1712-1714: the engine stops. A slot that is not running parks, then the RAM list is written. A running slot is never parked (decision 4).
     * A swap that still waits (QUIT came after a running request: the loop top saw QUIT with no active slot and left before idle) does not run: SWAPERR quitting. */
    void at_end(Slots& slots) {
        quit_swap();
        for (int s = 0; s < slots.size(); ++s) {
            if (!slots[s].active) park_slot(s, slots[s]);
        }
        park.stop_pass(slots.size(), [](int) -> const std::vector<int32_t>* { return nullptr; });
    }

    /* True from the accepted SWAP_* line until idle() takes it: the drain. The wrap sets commands.hooks.busy to this call (finding F1: pump must not wait for a line then). */
    bool swap_pending() const { return swap_kind_ != SwapKind::kNone; }
    size_t deferred() const { return defer_q_.size(); }
    /* The engine call run_model sets it when the swap failed AND the roll back to the old model failed: the engine holds no model. It is cleared by the next model swap that works. */
    void set_unloaded(bool v) { unloaded_ = v; }
    bool unloaded() const { return unloaded_; }

private:
    void park_slot(int slot, const Req& rq) {
        if (park.park_full_prefix() && !rq.cached_prefix.empty() && rq.cached_prefix.size() > rq.prompt_ckpt_prefix.size()) {
            if (park.has_prefix(rq.cached_prefix) || park.park_current(slot, rq.cached_prefix)) return;
        }
        if (!rq.prompt_ckpt_prefix.empty()) park.park_current(slot, rq.prompt_ckpt_prefix);
        else if (park.park_full_prefix() && !rq.cached_prefix.empty()) park.park_current(slot, rq.cached_prefix);
    }

    enum class SwapKind { kNone, kDrafter, kModel };   /* the one swap that waits; the other kind is refused while it waits */
    struct ImageState : ParkedState {
        explicit ImageState(std::vector<uint8_t> b) : image(std::move(b)) {}
        size_t bytes() const override { return image.size(); }
        bool serialize(std::vector<uint8_t>& out) const override { out = image; return true; }
        std::unique_ptr<ParkedState> clone() const override { return std::unique_ptr<ParkedState>(new ImageState(image)); }
        std::vector<uint8_t> image;
    };
    static constexpr char kPagedKvMagic[8] = {'O', 'N', 'E', 'P', 'K', 'V', '1', '\0'};
    struct PagedKvHdr {
        char magic[8];
        uint32_t version;
        int32_t fmt;
        int32_t align;
        int32_t reserved;
        int64_t n_tok;
        uint64_t block_b;
        uint64_t n_blocks;
        uint64_t state_b;
        uint64_t payload_hash;
    };
    static_assert(sizeof(PagedKvHdr) == 64, "PagedKvHdr size");
    static uint64_t paged_kv_hash(const uint8_t* kv_ptr, size_t kv_sz, const uint8_t* st_ptr, size_t st_sz) {
        const uint64_t h0 = conv_hash64(kv_ptr, kv_sz);
        return conv_hash64(st_ptr, st_sz, h0);
    }
    struct PagedKvState : ParkedState {
        PagedKvState(int32_t f, int32_t al, int64_t n, uint64_t bb, uint64_t nb,
                     std::vector<uint8_t> k, std::vector<uint8_t> s)
            : fmt(f), align(al), n_tok(n), block_b(bb), n_blocks(nb), kv(std::move(k)), state(std::move(s)) {}
        size_t bytes() const override { return sizeof(PagedKvHdr) + kv.size() + state.size(); }
        bool serialize(std::vector<uint8_t>& out) const override {
            PagedKvHdr h{};
            std::memcpy(h.magic, kPagedKvMagic, sizeof(kPagedKvMagic));
            h.version = 1;
            h.fmt = fmt;
            h.align = align;
            h.reserved = 0;
            h.n_tok = n_tok;
            h.block_b = block_b;
            h.n_blocks = n_blocks;
            h.state_b = state.size();
            h.payload_hash = paged_kv_hash(kv.empty() ? nullptr : kv.data(), kv.size(),
                                           state.empty() ? nullptr : state.data(), state.size());
            out.resize(sizeof(PagedKvHdr) + kv.size() + state.size());
            std::memcpy(out.data(), &h, sizeof(h));
            if (!kv.empty()) std::memcpy(out.data() + sizeof(h), kv.data(), kv.size());
            if (!state.empty()) std::memcpy(out.data() + sizeof(h) + kv.size(), state.data(), state.size());
            return true;
        }
        std::unique_ptr<ParkedState> clone() const override {
            return std::unique_ptr<ParkedState>(new PagedKvState(fmt, align, n_tok, block_b, n_blocks, kv, state));
        }
        int32_t fmt = 0;
        int32_t align = 0;
        int64_t n_tok = 0;
        uint64_t block_b = 0;
        uint64_t n_blocks = 0;
        std::vector<uint8_t> kv;
        std::vector<uint8_t> state;
    };
    enum class CkptKind { kPromptEnd, kMark, kShared };
    struct Ckpt {
        std::vector<int32_t> prefix;
        std::vector<uint8_t> image;
        int pos = 0;
        uint64_t stamp = 0;
        CkptKind kind = CkptKind::kPromptEnd;
        bool valid = false;
    };

    bool valid_slot(int slot) const { return slot >= 0 && static_cast<size_t>(slot) < ckpt_.size(); }
    int64_t named_share_pos(const Req& rq) const {
        if (rq.ckpt_shared <= 0) return 0;
        const int64_t sh = static_cast<int64_t>(rq.ckpt_shared);
        if (fam_ != nullptr && fam_->save_inside == nullptr && share_align_ > 1) {
            return (sh / static_cast<int64_t>(share_align_)) * static_cast<int64_t>(share_align_);
        }
        return sh;
    }
    int max_ckpt_slots() const { return cfg.ckpt_slots > 0 ? cfg.ckpt_slots : 1; }
    bool ckpt_enabled() const { return cfg.ckpt_min_prompt > 0; }
    double now_ms() const { return (clock_ ? clock_() : now_s()) * 1000.0; }

    /* Prune marks <= pos and arm ckpt_at / ckpt_pending consistently from started() and first_step() (KEEPREVIEW H2). */
    void arm_ckpts(Req& rq, int pos) {
        const bool text = rq.embed_idx.empty();
        rq.ckpt_marks.erase(std::remove_if(rq.ckpt_marks.begin(), rq.ckpt_marks.end(),
                                           [pos](int p) { return p <= pos; }),
                            rq.ckpt_marks.end());
        const bool want_end = ckpt_enabled() && text && rq.prompt_len >= cfg.ckpt_min_prompt && pos < rq.prompt_len - 1;
        if (max_ckpt_slots() > 1) {
            if (!rq.ckpt_marks.empty()) {
                rq.ckpt_at = rq.ckpt_marks.front();
                rq.ckpt_pending = true;
            } else {
                rq.ckpt_at = 0;
                rq.ckpt_pending = want_end;
            }
        } else {
            rq.ckpt_pending = want_end;
            if (!rq.ckpt_pending && text && !rq.ckpt_marks.empty()) {
                rq.ckpt_at = rq.ckpt_marks.front();
                rq.ckpt_pending = true;
                /* KEEPREVIEW N4: log extra dropped marks when ckpt_slots==1 and trim so first_step does not log again. */
                if (rq.ckpt_marks.size() > 1) {
                    if (log_ != nullptr) {
                        std::fprintf(log_, "[one-serve] note: slot %d ckpt_slots=1 ignores %zu extra request mark(s)\n", rq.slot, rq.ckpt_marks.size() - 1);
                    }
                    rq.ckpt_marks.resize(1);
                }
            } else {
                if (rq.ckpt_pending && text && !rq.ckpt_marks.empty()) {
                    if (log_ != nullptr) {
                        std::fprintf(log_, "[one-serve] note: slot %d ckpt_slots=1 ignores %zu request mark(s)\n", rq.slot, rq.ckpt_marks.size());
                    }
                    rq.ckpt_marks.clear();
                }
                rq.ckpt_at = 0;
            }
        }
    }

    /* CFIX rank 5: true when the slot holds a valid checkpoint at prompt_len - 1 whose prefix is the first prompt_len - 1 tokens of THIS request (a stale image of another prompt does not count). */
    bool has_prev_ckpt(const Req& rq) const {
        if (rq.prompt_len < 2 || static_cast<size_t>(rq.prompt_len) > rq.prompt_ids.size()) return false;
        const Ckpt* c = find_ckpt_at(rq.slot, rq.prompt_len - 1);
        if (c == nullptr || c->prefix.size() != static_cast<size_t>(rq.prompt_len - 1)) return false;
        return std::equal(c->prefix.begin(), c->prefix.end(), rq.prompt_ids.begin());
    }

    Ckpt* find_ckpt_at(int slot, int pos) {
        if (!valid_slot(slot)) return nullptr;
        for (Ckpt& c : ckpt_[static_cast<size_t>(slot)]) if (c.valid && c.pos == pos) return &c;
        return nullptr;
    }
    const Ckpt* find_ckpt_at(int slot, int pos) const {
        if (!valid_slot(slot)) return nullptr;
        for (const Ckpt& c : ckpt_[static_cast<size_t>(slot)]) if (c.valid && c.pos == pos) return &c;
        return nullptr;
    }
    void upsert_ckpt(int slot, int pos, const std::vector<int32_t>& prefix, std::vector<uint8_t>&& img, CkptKind kind) {
        if (!valid_slot(slot)) return;
        std::vector<Ckpt>& list = ckpt_[static_cast<size_t>(slot)];
        const int cap = max_ckpt_slots();
        if (cap <= 1) {
            if (list.empty()) list.resize(1);
            Ckpt& c = list[0];
            c.prefix = prefix;
            c.image = std::move(img);
            c.pos = pos;
            c.kind = kind;
            c.stamp = ++ckpt_stamp_;
            c.valid = true;
            return;
        }
        for (Ckpt& c : list) {
            if (c.valid && c.pos == pos) {
                if (!prefix.empty()) c.prefix = prefix;
                c.image = std::move(img);
                if (kind == CkptKind::kShared) c.kind = CkptKind::kShared;
                c.stamp = ++ckpt_stamp_;
                return;
            }
        }
        list.erase(std::remove_if(list.begin(), list.end(), [](const Ckpt& c) { return !c.valid; }), list.end());
        if (static_cast<int>(list.size()) >= cap) {
            /* Ruling AL.1 C1: when the list is full, the oldest entry that is not of kind shared leaves. */
            size_t victim = list.size();
            for (size_t i = 0; i < list.size(); ++i) {
                if (list[i].kind == CkptKind::kShared) continue;
                if (victim == list.size() || list[i].stamp < list[victim].stamp) victim = i;
            }
            if (victim == list.size()) {
                victim = 0;
                for (size_t i = 1; i < list.size(); ++i) if (list[i].stamp < list[victim].stamp) victim = i;
            }
            list.erase(list.begin() + static_cast<std::ptrdiff_t>(victim));
        }
        Ckpt c;
        c.prefix = prefix;
        c.image = std::move(img);
        c.pos = pos;
        c.kind = kind;
        c.stamp = ++ckpt_stamp_;
        c.valid = true;
        list.push_back(std::move(c));
    }
    void prune_ckpts_after(int slot, int pos) {
        if (!valid_slot(slot)) return;
        std::vector<Ckpt>& list = ckpt_[static_cast<size_t>(slot)];
        list.erase(std::remove_if(list.begin(), list.end(), [pos](const Ckpt& c) { return !c.valid || c.pos > pos; }), list.end());
    }

    /* The checkpoint can be used when the slot still holds the rows that it covers (decision 2). */
    bool ckpt_usable(const Req& rq) const {
        if (!valid_slot(rq.slot)) return false;
        const std::vector<Ckpt>& list = ckpt_[static_cast<size_t>(rq.slot)];
        if (list.empty()) return false;
        const Ckpt& c = list[0];
        const size_t n = rq.prompt_ckpt_prefix.size();
        return c.valid && static_cast<size_t>(c.pos) == n && rq.cached_prefix.size() >= n &&
               strata_pfx_common(rq.prompt_ckpt_prefix.data(), n, rq.cached_prefix.data(), rq.cached_prefix.size()) == n;
    }
    bool ckpt_usable_entry(const Req& rq, const Ckpt& c) const {
        const size_t n = c.prefix.size();
        return c.valid && n > 0 && static_cast<size_t>(c.pos) == n && rq.cached_prefix.size() >= n &&
               strata_pfx_common(c.prefix.data(), n, rq.cached_prefix.data(), rq.cached_prefix.size()) == n;
    }
    bool restore_ckpt_entry(Req& rq, size_t idx, int n) {
        if (!valid_slot(rq.slot)) return false;
        const std::vector<Ckpt>& list = ckpt_[static_cast<size_t>(rq.slot)];
        if (idx >= list.size()) return false;
        const Ckpt& c = list[idx];   /* ckpt_usable has checked the image, the position and the rows */
        if (!mem_image_valid(fam_, image_b_, c.image)) return false;
        return fam_->restore(fam_, rq.slot, n, c.image.empty() ? nullptr : c.image.data()) == 0;
    }
    /* The slot gets a clean state through the family; the prefix, the checkpoint and the table of the shared start go with it. */
    void reset_slot(Req& rq) {
        if (!valid_slot(rq.slot)) return;
        if (pfx_ladder_slot_ == rq.slot) pfx_ladder_slot_ = -1;
        fam_->slot_reset(fam_, rq.slot);
        rq.cached_prefix.clear();
        rq.prompt_ckpt_prefix.clear();   /* an image is used only with its prefix (ckpt_usable): no prefix, no use */
        if (max_ckpt_slots() > 1) ckpt_[static_cast<size_t>(rq.slot)].clear();
        else if (!ckpt_[static_cast<size_t>(rq.slot)].empty()) ckpt_[static_cast<size_t>(rq.slot)][0].valid = false;
        img_[static_cast<size_t>(rq.slot)] = 0;
        if (share.reset) share.reset(rq.slot);
    }
    /* A swap: no slot keeps a prefix, a checkpoint, a parked conversation or a shared start (decision 3). */
    void forget_all(const char* why) {
        for (int s = 0; s < slots_.size(); ++s) {
            slots_[s].cached_prefix.clear();
            slots_[s].prompt_ckpt_prefix.clear();
            ckpt_[static_cast<size_t>(s)].assign(1, Ckpt());   /* free the image bytes */
            img_[static_cast<size_t>(s)] = 0;
            adopted_in_reuse_[static_cast<size_t>(s)] = 0;
            no_pfx_[static_cast<size_t>(s)] = 0;
        }
        pfx_ladder_slot_ = -1;
        pfx_chosen_ = false;
        park.invalidate(why);
        if (share.drop) share.drop();
    }
    /* The spec rows can change with the drafter or the model: the image size is read again after the swap call (a stale size would overflow the buffer of a save).
     * A bad spec: no checkpoint. */
    bool refresh_spec() {
        MemState ms;
        std::string why_spec;
        if (mem_state_from_spec(fam_, &ms, &why_spec)) { image_b_ = ms.image_b; return true; }
        cfg.ckpt_min_prompt = 0;
        if (log_ != nullptr) std::fprintf(log_, "[one-serve] the spec after the swap is bad (%s): no checkpoint\n", why_spec.c_str());
        return false;
    }
    static bool is_request_line(const std::string& l) { return l.rfind("GEN ", 0) == 0 || l.rfind("BGEN ", 0) == 0 || l.rfind("BCO ", 0) == 0; }
    void defer(const std::string& line) {
        if (defer_q_.size() >= cfg.max_defer) emit_line(proto::line_err(swap_kind_ == SwapKind::kModel ? "busy: model swap draining" : "busy: drafter swap draining"));
        else defer_q_.push_back(line);
    }
    void emit_line(const std::string& l) { proto::emit(out_, l); }
    /* QUIT with a swap that waits: the swap does not run, the client gets SWAPERR quitting, and the request lines that wait go with it (no process is left to run them). */
    void quit_swap() {
        if (swap_kind_ == SwapKind::kNone) return;
        swap_kind_ = SwapKind::kNone;
        defer_q_.clear();
        emit_line(proto::line_swaperr("quitting"));
    }
    /* A SWAP_* line: the hook of the engine checks it (path, digest) before the drain. already_pending: a swap of this kind waits; the other kind is refused here. */
    bool begin(SwapKind kind, const std::string& line) {
        const bool model = kind == SwapKind::kModel;
        std::string err;
        if (unloaded_ && !model) err = "engine_unloaded";
        else if (swap_kind_ != SwapKind::kNone && swap_kind_ != kind) err = "swap_already_pending";
        else if ((model ? swap.begin_model : swap.begin_drafter)(line, swap_kind_ == kind, err)) {
            if (swap_kind_ == SwapKind::kNone) t_swap_ms_ = now_ms();
            swap_kind_ = kind;
            return true;
        }
        emit_line(proto::line_swaperr(err));
        return true;
    }
    /* STOP or BSTOP <slot> with no running request to cancel: the first request line that waits for the swap and fits goes out with the lines of a request that ends with the reason
     * cancel (the order of Step::finish): GEN gets DONE; BGEN gets DONE and BADM <slot> 0, because it was never admitted (the admit lines come from Commands::generate, after the swap).
     * A BGEN line of another slot stays. A line that waits and has a fault gets its ERR line now (it would get it after the swap). */
    bool cancel_held(const std::string& line) {
        const bool slot_form = line[0] == 'B';
        int slot = 0;
        if (slot_form && !proto::parse_bstop(line, slots_.size(), slot)) return true;   /* no slot ("BSTOP x"): the line does nothing */
        for (std::deque<std::string>::iterator it = defer_q_.begin(); it != defer_q_.end(); ++it) {
            if (it->rfind(slot_form ? "BGEN " : "GEN ", 0) != 0) continue;
            proto::ParsedGen pg;
            std::string perr;
            const bool ok = proto::parse_gen_cmd(*it, pg, perr);
            if (slot_form && (!ok || pg.slot != slot)) continue;
            if (!ok) {
                emit_line(proto::line_err(perr));
            } else {
                proto::DoneFields d;
                d.prompt_len = static_cast<int>(pg.ids.size());
                d.reason = "cancel";
                emit_line(proto::line_done(d));
                if (slot_form) emit_line(proto::line_badm(slot, false));
            }
            defer_q_.erase(it);
            break;
        }
        return true;
    }

    Slots& slots_;
    strata_family* fam_;
    std::FILE* out_;
    std::FILE* log_;
    std::function<double()> clock_ = now_s;
    std::vector<std::vector<Ckpt>> ckpt_;
    uint64_t ckpt_stamp_ = 0;
    std::vector<char> img_;   /* 1: the state of the slot came from a request with image rows (decision 5) */
    std::vector<int> adopted_in_reuse_;   /* >0: reuse() adopted a shared start of this length (preserves pfx_tokens across started()) */
    std::vector<char> no_pfx_;            /* 1: reuse() forbids shared-start retry in started()/first_step (Contract S/G) */
    uint64_t image_b_ = 0;
    bool concurrent_adopt_ = false;
    bool paged_share_ = false;
    int share_align_ = 1;
    int pfx_ladder_slot_ = -1;
    bool pfx_chosen_ = false;
    bool pfx_keep_ladder_ = false;
    bool pfx_collapse_adopt_ = false;
    SwapKind swap_kind_ = SwapKind::kNone;
    bool unloaded_ = false;
    double t_swap_ms_ = 0.0;
    std::deque<std::string> defer_q_;   /* the request lines that wait for the swap, in the order of arrival */
};

}  // namespace serve
}  // namespace one
}  // namespace strata

#endif  // STRATA_ONE_SERVE_KEEP_HPP
