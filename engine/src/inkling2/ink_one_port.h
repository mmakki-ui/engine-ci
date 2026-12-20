// ink_one_port.h - unit I-WRAP (step E3): the Inkling2 backend as a family of the ONE ENGINE. ASD-STE100. Host code. Header only.
// The class Wrap holds a `strata_family` (core/one_family.hpp) and wraps the calls of InkBackend (ink_backend.h) that have the owner K1 or K3 in
// desk/qwen4/plan/e1/C11.md table A. The core loop (core/one_serve*.hpp) can then run Inkling2 through the same port as the other families.
// Design: desk/qwen4/plan/e1/ONE-PAGE-CORE-DESIGN.md section 1 (the port) and section 6 (row I-WRAP); rulings desk/qwen4/plan/rulings/ESC-PORT-HOLES.md.
// Nothing in the engine includes this file yet (unit I-LOOP does). With no include the bytes that ran before are the bytes that run now.
// The file holds no scheduler, no KV pool, no sampler, no parser and no drafter. It reads no switch and no environment variable.
//
// Port call           Backend call (C11 table A row)
//   accepts           the size guard rows of ink_one_sizes.h (kInkSizesGuard), one row at a time through strata_one_guard (row 6 init, owner K1)
//   open              init (row 6); after a close (a model swap, HS-3): Cfg::reopen first (the model file of the swap opens), then init
//   close             unload_model (row 37)
//   probe_file        HS-3: the manifest rows of a file that may load next (Cfg::probe into a local object): geometry, stop IDs, expert sizes and format; no card memory
//   spec              2 rows: kv (length), shortconv (snapshot_then_replay)
//   slot_open         alloc_slot (row 7)
//   slot_reset        reset_slot (row 9)
//   step              forward_batch (row 20), h1_set and h1_get (rows 29, 30), snapshot_slot before a verify window (row 10)
//   commit            rollback_slot (row 11)
//   save, restore     save_prompt_checkpoint and restore_prompt_checkpoint (rows 12, 13); the image stays in the backend
//   park_port()       can_park, conversation_identity, park_slot, parked_from_bytes, unpark_slot (rows 14 to 18) as the core ParkPort of unit KEEP
// Calls that stay NULL: chain_head, chain_observe, chain_catch_up (Inkling2 has no MTP chain),
// kv_pos_bytes and kv_table (the KV of Inkling2 is not a paged block table of the core).
// experts stays NULL by default and is bound to Wrap::t_experts when Cfg::experts is populated (gap a).
// U-WRAP (ID-3, desk/qwen4/plan/rulings/RULING-ID3-UNITS.md section 4.2): the 2 fused calls are set when Cfg::draft_ok is set: fused_step on dspark_spec_step_greedy (one slot), and fused_forest on
//   msf_forest_step_greedy (2 to 4 slots) when Cfg::forest_slots is 2 or more. The DFlash2 drafter of Inkling2 gives its drafts through these 2 device calls only (ink_cuda_backend.cu:1612: dspark_draft gives 0
//   under DFlash2), so it enters the core draft path through them and not through Draft::add.
// ID3 U-WORK (desk/qwen4/plan/rulings/ESC-ID3-HOLES.md section 2): the optional port call work(slot, on, queue_depth) = the 4 old places of the work flag and the queue probe: ink_serve.h:558 (set_queue_probe),
//   :592 (e2_work_set false at a request end), :691 (e2_work_set true at the admit), :1726 (e2_work_set false at the end at the admit). The wrap owns no rule: do_work sets the depth that the probe of the backend reads
//   and calls ink_e2::e2_work_set, which is the one owner of the N rule (ink_e2.h:290). The flag and the depth go in ONE call: the reserve hook of the backend reads the probe inside the admit (ink_cuda_backend.cu:688).
//   The constructor sets the probe of the backend; the destructor clears it (the probe holds a pointer to this object).
// Backend calls with no port call (the owner is not K1 or K3, or the call has no caller): backend_name, device_info, stats, effective_max_ctx,
// kv_reachable_tokens (K4, K6, K7), free_slot (no caller: C11.md:149), lkp_result (no caller), dspark_draft, lkp_offer, swap_drafter (K8, K6),
// pfx_rung, pfx_choose, pfx_restore (K3; unit U2 binds them on the KEEP calls), encode_image. draft_hooks() below binds dpsser_bind, df2_bind_slot, msf_active, df2_slot_ready, msf_is_resident and df2_read_end on the draft hooks.
//
// E34-FIX (the owed items of desk/qwen4/plan/reviews/E34-WAVE2-r1-opus.md):
// R1  logits_width(): the width of one logits row is m.vocab_unpadded (the backend writes rows of that width), NOT the padded m.vocab. The main of the one engine reads the row
//     m.vocab_unpadded (one_main.cpp, R_VOCAB_UNP) and sets StepConfig::vocab from it; logits_width() is the same number from the model file, for the check of the caller.
// F1  serve_rows_from_pair(): the Inkling2 path sets the 9 rows pair.serve.* of the core sampler and loop test from the facts, at the START; a missing or bad row is a fault with its name.
// 4   THE GATE CONTRACT of the DSpark object (ink_one_dr.h, INK_ONE_DSPARK). The engine type DsT of the object has ONE function `gate(slot, anchor_pos)` in place of the whole range
//     ink_cuda_backend.cu:1603-1621 of dspark_draft. That range holds 15 guards and side effects (the list with the lines is ink_one_gate.h):
//       dps2_map, dps2_hi, ready (initialized_, ls_active, dspark_ ready), bound_slot (dps_bound_, dspark_slot_), df2_off, pos_range, tm1_note, e2_plan, kvseen,
//       dsr_cap, dsr_valid, kv_caps (ensure_global_kv_cap, ensure_ctx_cap), b1_ctl, drc, pln.
//     The gate holds ALL of them, in this order, with their side effects. The line 1624-1648 (the T6 trace and ink_mk) belongs to the draft8 call and to the result of the object, not to the gate.
//     CHECK: a real adapter declares `static constexpr unsigned kGateGuards = ink_one_gate::kAll;` and adds `static_assert(ink_one_port::gate_contract_met<Adapter>(), "gate")` (compile time).
//     The object refuses to open an engine type whose mask is not kAll (run time, tests/one/e3/I-DSPARK.sh part 2b). The mask is a declaration: the test of the real adapter proves each guard.
// 5   THE OWNER OF THE TAP ROWS is the BACKEND. One read for each row: forward_batch reads the rows inside itself when StepBatch::capture_taps is set (ink_cuda_backend.cu:1412-1414,
//     :1508-1510). This wrap sets capture_taps from want_taps and gives the core a PRESENCE HANDLE only (n_taps 1, tap_width 0, ptrs to a nullptr row: nobody reads a row through it), and the
//     DSpark object reads none (ink_one_dr.h, cb_observe). The handle is needed: core/one_serve_draft.hpp:172 marks a slot LOST (no drafter for the rest of the request) when a plain pass
//     gives no tap rows (n_taps <= 0 or ptrs NULL). With n_taps 0 the core would never run the drafter. Evidence for the owner:
//     the old read has side effects that only the backend can run (the ink/dsr clip of the row count, the ensure_ctx_cap call, the bound slot dspark_slot_ = dps_bound_), and the tap rows
//     are card memory of the runner (ink_tap_ptrs), which the wrap has no pointer to. Test: tests/one/e3/I-WRAP.sh (T7: one read for each step with want_taps) and I-DSPARK.sh part 3b.
// 6   accepts refuses the row pair.draft.forest above kMaxVerifySlots (1): the backend has ONE snapshot buffer, and a forest round puts 2 or more slots in one verify step. The refusal is at
//     the start, with the name of the row (strata_fam_check: exit 2), and not at the first forest round (do_step still refuses 2 verify slots as a second guard).
//     U3: the limit is Cfg::max_verify_slots (default kMaxVerifySlots = 1). The wrap takes ONE snapshot for each verify slot (snapshot_slot before the pass, rollback_slot in commit, one window for each slot).
//     U-WRAP: the row is also allowed up to Cfg::forest_slots, the most slots of one fused forest call. max_verify_slots STAYS 1: snapshot_slot writes ONE buffer, also under MSF (ink_cuda_backend.cu:1156-1161);
//     the buffers for each slot (d_sconv_snap_msf_, :571-575) are written only inside msf_forest_step_greedy (:3166), which the fused forest calls.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "ink_backend.h"
#include "ink_expert_fam.h"
#include "ink_batch.h"
#include "ink_one_conv.h"   // HOST-I: park_port (the one adapter of the backend park calls)
#include "../one/core/one_admit.hpp"   // ID3 U-WORK: WorkTracker in one_admit.hpp (core-owned session active flag)
#include "ink_manifest.h"
#include "ink_one_gate.h"
#include "ink_one_sizes.h"
#include "ink_one_params.h"
#include "../one/core/one_family.hpp"
#include "../one/core/one_sample.hpp"       // serve_rows_from_facts (the core reader of the 9 serve rows)
#include "../one/core/one_serve_draft.hpp"   // strata::one::serve::DraftHooks (the draft hooks bind, ready, resident, read_end)
#include "../one/core/one_serve_keep.hpp"   // strata::one::serve::ParkPort (the core type; this file adds no store)

namespace ink_one_port {

// The most verify slots that one step of the backend can hold, by default: the backend has ONE snapshot buffer (snapshot_slot), so ONE slot has a verify window at a time (do_step, item 6).
enum : int { kMaxVerifySlots = 1 };   // an enum, not a variable: the header holds no data symbol

// What the wrap needs. The caller (unit I-LOOP) owns the backend and the model file; both must outlive the wrap.
struct Cfg {
    ink2::InkBackend* be = nullptr;
    const ink2::InkModelFile* model = nullptr;   // init reads it; the vocabulary of the logits rows and the size of the ShortConv state come from it
    ink2::BackendOpts opts;                      // init gets it as it is; opts.parallel is the count of slots, opts.kv_dtype goes to alloc_slot
    int max_ctx = 0;                             // the context of a slot for alloc_slot; 0 = opts.max_ctx
    uint64_t kv_slot_bytes = 0;                  // the K/V bytes of one slot, for the spec row kv (the caller reads them from the backend; 0 = not known)
    bool h1 = false;                             // the card token (ink/h1) lever: false = h1_set is never called. The caller sets it from a data row (O-08.1)
    // U3 (RULING-GENERATE-ILOOP.md 2.2, OPUS item 5 form b): the wrap takes ONE snapshot for each verify slot (snapshot_slot(slot) before the pass, rollback_slot(slot, n) in commit).
    // The count of verify slots of one step is at most this value. The default 1 is the old backend (one snapshot buffer: a second snapshot would overwrite the first). The caller raises it
    // only for a backend that holds one snapshot for each slot (U2 seam, from a backend capability). Above 1 and with no such backend the rollback of a slot is wrong: so the default stays 1.
    int max_verify_slots = kMaxVerifySlots;
    // U2 (RULING-GENERATE-ILOOP.md 2.2): the seam (ink_one_seam.h) calls backend.init BEFORE it builds the wrap, because kv_slot_bytes comes from the backend bytes per position, and the backend knows
    // them only after init. be_ready = true: the port call open does not call init a second time (the backend is up). The call close (unload_model) clears the flag, so a later open starts the backend again.
    bool be_ready = false;
    // U-WRAP (RULING-ID3-UNITS.md 4.2 item 1): the 2 fused calls. draft_ok = the old test `use_dspark && adl_drafts_ok()` (ink_serve.h:509, :1312, :1383): the seam gives it; not set = the wrap has no fused call
    // (the bytes of today). The wrap reads it at each call, because the adaptive loop changes it at run time. forest_slots = the most slots of ONE fused forest call (the backend takes at most 4: ink_cuda_backend.cu:3076);
    // 0 or 1 = no fused forest. max_verify_slots stays 1 (the buffers for each slot of MSF serve only the fused forest).
    std::function<bool()> draft_ok;
    int forest_slots = 0;
    // HS-3 (the hot swap of the one main, unit HS-3): the 2 calls that need a model file. The seam gives them (it gets the file calls from ink_main.cpp), so this header links no file loader.
    //   reopen  the open of the family after a close (the backend was unloaded: be_ready is false): the model file of the swap opens again, then the backend starts on it. NULL = the open calls init only.
    //   probe   read the manifest of a file that may load next into a LOCAL object; no change of the model that runs, no card memory. NULL = the family has no probe_file.
    std::function<bool(std::string& err)> reopen;
    std::function<bool(const std::string& path, ink2::InkModelFile& out, std::string& err)> probe;
    // Optional expert mover port (default empty -> fam_.experts stays NULL; populated -> Wrap::t_experts binds to one_mover::Mover).
    ink2::InkBackend::ExpertPort experts;
    ink2::InkBackend::KvOpsPort kv_ops;
};

// HS3-S2: the text of the single path rule. The model file of Inkling2 is ONE path (a .strata file, a .gguf file or a folder): InkModelFile::open reads one path and finds the other shards of a split file by
// the name (gguf_reader.hpp), or in the folder. A second path would be ignored with no word, so the seam (open_reader) and the probe (probe_file) refuse a count of paths other than 1 with this text (one_path_rule).
inline const char* one_path_rule() { return "the family takes one model path (a file or a folder), not a list of shards: give one --model"; }   // a function, not a variable: the header holds no data symbol (kMaxVerifySlots)

// The 2 stop rows of the manifest as facts: the old loop stops at c.eos_token_id and at c.eot_token_id (ink_serve.h:572-574). The main of the one engine
// reads the rows m.eos_token_id and m.eot_token_id (one_main.cpp, R_EOS and R_EOT). This is the writer that the E2 review (N, open item 5) asked for.
inline void loader_rows(const ink2::InkModelFile& mf, strata_one_facts* f) {
    strata_one_set_num(f, "m.eos_token_id", (long long) mf.m.c.eos_token_id);
    strata_one_set_num(f, "m.eot_token_id", (long long) mf.m.c.eot_token_id);
}

// F1 (E34-WAVE2-r1-opus 2.3): the 9 rows pair.serve.* are DATA of the pair file (data/one/pair-msi-stealth16-a1vig-ink.txt). The Inkling2 main calls this ONCE, right after the data files are read
// and before the first request: the rows go to the core table (sample::serve_rows_set) and a row that is missing or bad stops the START with its name (0 = set, -1 = fault, why names the row).
// The core has no fallback file: with no call the first sample is a fault (exit 2). The reader is the core one (the same one as one_main.cpp): this file adds no copy.
inline int serve_rows_from_pair(const strata_one_facts* f, std::string* why) { return strata::one::sample::serve_rows_from_facts(f, why); }

// The gate contract (item 4 above) as a compile time check: true when the engine type DsT of the DSpark object declares all guards of the gate.
template <class DsT>
constexpr bool gate_contract_met() { return DsT::kGateGuards == ink_one_gate::kAll; }

class Wrap {
public:
    explicit Wrap(const Cfg& c) : c_(c) {
        build_spec();
        win_.assign(static_cast<size_t>(std::max(1, c_.opts.parallel)), Win());
        std::memset(&fam_, 0, sizeof(fam_));
        fam_.accepts = &Wrap::t_accepts;
        fam_.open = &Wrap::t_open;
        fam_.close = &Wrap::t_close;
        fam_.spec = &Wrap::t_spec;
        fam_.slot_open = &Wrap::t_slot_open;
        fam_.slot_reset = &Wrap::t_slot_reset;
        fam_.step = &Wrap::t_step;
        fam_.commit = &Wrap::t_commit;
        fam_.save = &Wrap::t_save;
        fam_.restore = &Wrap::t_restore;
        if (c_.draft_ok) fam_.fused_step = &Wrap::t_fused;
        if (c_.draft_ok && c_.forest_slots >= 2) fam_.fused_forest = &Wrap::t_fused_forest;
        fam_.work = &Wrap::t_work;   // ID3 U-WORK
        if (c_.be != nullptr && !c_.kv_ops.ok()) (void) c_.be->kv_ops_port(c_.kv_ops);
        kv_ops_tbl_ = {&Wrap::t_kv_step, &Wrap::t_kv_reset, &Wrap::t_kv_note, &Wrap::t_kv_hint, &Wrap::t_kv_pool_hooks, &Wrap::t_kv_hooks_held};
        if (c_.kv_ops.ok()) fam_.kv_ops = &kv_ops_tbl_;
        if (c_.experts.ok()) fam_.experts = &Wrap::t_experts;
        if (c_.probe) fam_.probe_file = &Wrap::t_probe_file;   // HS-3: the rows of the file of a swap, before the drain
        fam_.post_close_reset = &Wrap::t_post_close_reset;   // FIX-HSINK-86MIB: reset CUDA device context after VmmPools release
        fam_.self = this;
        if (c_.be != nullptr) c_.be->set_queue_probe([this]() { return depth_; });   // ID3 U-WORK: the real queue source of the reserve rule (the old call, ink_serve.h:558)
    }
    ~Wrap() { if (c_.be != nullptr) c_.be->set_queue_probe(nullptr); }   // the probe holds this pointer: the backend must not call it after the wrap is gone
    Wrap(const Wrap&) = delete;
    Wrap& operator=(const Wrap&) = delete;

    strata_family* family() { return &fam_; }
    // R1: the width of one logits row that this wrap gives the core = vocab_unpadded of the model file (0 when there is no model file).
    int logits_width() const { return vocab(); }
    const std::string& last_error() const { return err_; }
    bool selfcheck(std::string& why) { return c_.be->selfcheck(why); }   // row 43 (K1): a test hook, not a port call

    // U3 (RULING-GENERATE-ILOOP.md 2.3 row U3 and 2.5), U-WRAP (RULING-ID3-UNITS.md 4.2 item 7): the draft hooks of the core (core/one_serve_draft.hpp DraftHooks) from the backend calls of C11 table A.
    // The caller (the seam) gives the hooks to the Draft object. The hooks hold no rule of their own: each is the call of the old loop.
    //   bind      MSF on: df2_bind_slot (the old calls, ink_serve.h:1165, :1189, :1237, :1376); MSF off: dpsser_bind (row 24; ink_serve.h:1116). dpsser_bind returns at once under MSF (ink_cuda_backend.cu:2845).
    //   ready     MSF on: df2_slot_ready(slot, pos) (the old test of the forest set, ink_serve.h:1285); MSF off: true with no call. The core uses it for the forest set and the port round only, not for the fused step.
    //   resident  msf_is_resident (the K cap of the plan: ink_serve.h:1159, :1169; the one main gives it to SchedPlan)
    //   read_end  df2_read_end(slot, end): the prompt end of a slot whose read rows are in the batch (ink_serve.h:1606; the backend returns at once with no DFlash2: ink_cuda_backend.cu:2927)
    // No hook for the pick of the forest slots: with `ready` and the row pair.draft.forest the core default (the first k_cap ready slots in slot order) is the old rule (ink_serve.h:1281-1292).
    // The fused device calls msf_forest_step_greedy and dspark_spec_step_greedy are the port calls fused_forest and fused_step of the family, not hooks.
    void draft_hooks(strata::one::serve::DraftHooks& h) {
        ink2::InkBackend* be = c_.be;
        h.bind = [be](int slot) { if (be->msf_active()) be->df2_bind_slot(slot); else be->dpsser_bind(slot); };
        h.ready = [be](int slot, int64_t pos) { return !be->msf_active() || be->df2_slot_ready(slot, static_cast<int>(pos)); };
        h.resident = [be](int slot) { return be->msf_is_resident(slot); };
        h.read_end = [be](int slot, int end) { be->df2_read_end(slot, end); };
    }

    // The park store of unit KEEP gets the park calls of the backend (rows 14 to 18) plus Contract P can_unpark_slot. A call that the backend does not do answers "cannot" as before.
    strata::one::serve::ParkPort park_port() {
        strata::one::serve::ParkPort p = ink_one_conv::park_port(c_.be);
        ink2::InkBackend* be = c_.be;
        p.can_unpark = [be](int slot, int n, const strata::one::serve::ParkedState& st) { return be->can_unpark_slot(slot, n, st); };
        return p;
    }

private:
    // The presence handle of the tap rows (item 5): ONE row pointer that is nullptr. The tap rows stay in the backend; the core only tests that taps are there.
    static constexpr const void* const kTapHandle[1] = {nullptr};

    // The rows of the last verify window of a slot: the first position and the count. n = 0: no window.
    struct Win { int64_t pos0 = 0; int n = 0; };
    struct VWin { int slot = 0; int64_t pos0 = 0; int n = 0; };   // the window of one slot in the batch that is being built

    int max_verify_slots() const { return std::max(1, c_.max_verify_slots); }

    int fail(const std::string& why) {
        err_ = why;
        std::fprintf(stderr, "[ink-one-port] %s\n", why.c_str());
        return -1;
    }
    bool slot_ok(int slot) const { return slot >= 0 && static_cast<size_t>(slot) < win_.size(); }
    int vocab() const { return c_.model != nullptr ? c_.model->m.c.vocab_unpadded : 0; }   // the logits rows of forward_batch are vocab_unpadded wide

    void build_spec() {
        // The bytes of the ShortConv state of one slot: the formula of SlotShortConvState::bytes() (ink_batch.h:405): 4 arrays of BF16.
        uint64_t sc = 0;
        if (c_.model != nullptr) {
            const ink2::InkCfg& m = c_.model->m.c;
            const uint64_t nv = static_cast<uint64_t>(m.n_visits);
            const uint64_t kvd = static_cast<uint64_t>(m.n_kv) * static_cast<uint64_t>(m.head_dim);
            const uint64_t hid = static_cast<uint64_t>(m.hidden);
            sc = (2 * nv * 3 * kvd + 2 * nv * 3 * hid) * sizeof(uint16_t);
        }
        // in_image is 0 for both rows: the checkpoint image stays inside the backend (save_prompt_checkpoint), so the core keeps no image bytes for it.
        strata_fam_state kv = {"kv", c_.kv_slot_bytes, STRATA_FAM_RB_LENGTH, 0};
        strata_fam_state sconv = {"shortconv", sc, STRATA_FAM_RB_SNAPSHOT_THEN_REPLAY, 0};
        spec_.clear();
        spec_.push_back(kv);
        spec_.push_back(sconv);
    }

    // ---- the calls ------------------------------------------------------------------------------------------------------------------------------
    int do_open(char* why, size_t nwhy) {
        if (c_.be == nullptr || c_.model == nullptr) { std::snprintf(why, nwhy, "no backend or no model file in the wrap"); return -1; }
        if (c_.be_ready) return 0;   // U2: the seam did the init
        std::string e;
        if (c_.reopen && !c_.reopen(e)) {   // HS-3: a swap closed the family; the file of the swap opens again before the backend starts on it
            std::snprintf(why, nwhy, "%s", e.c_str());
            return -1;
        }
        if (!c_.be->init(*c_.model, c_.opts, e)) {
            std::snprintf(why, nwhy, "%s", e.c_str());
            return -1;
        }
        c_.be_ready = true;   // HS3-N1: the backend is up; a second open with no close between does not start it again (close clears the flag)
        return 0;
    }

    int do_slot_open(int slot) {
        if (!slot_ok(slot)) return fail("slot " + std::to_string(slot) + " is out of range");
        std::string e;
        const int ctx = c_.max_ctx > 0 ? c_.max_ctx : c_.opts.max_ctx;
        if (!c_.be->alloc_slot(slot, ctx, c_.opts.kv_dtype, e)) return fail("alloc_slot " + std::to_string(slot) + ": " + e);
        win_[static_cast<size_t>(slot)] = Win();
        return 0;
    }

    int do_step(const strata_fam_batch* b, strata_fam_out* out) {
        if (b == nullptr || out == nullptr || b->n < 0 || (b->n > 0 && b->rows == nullptr)) return fail("step: a bad batch");
        sb_.clear();
        int n_want = 0;
        bool all_token = true;
        vw_.clear();   // the verify windows of this batch: one for each slot (U3: one snapshot for each slot)
        for (int i = 0; i < b->n; ++i) {
            const strata_fam_row& r = b->rows[i];
            if (!slot_ok(r.slot)) return fail("step: slot " + std::to_string(r.slot) + " is out of range");
            if (r.pos < 0 || r.pos > INT32_MAX) return fail("step: position " + std::to_string(static_cast<long long>(r.pos)) + " is out of range");
            if (r.embed_row1 < 0 || (r.embed_row1 > 0 && b->embeds == nullptr)) return fail("step: an image row has no embeds");
            const bool want = r.want_logits != STRATA_FAM_WANT_NONE;
            sb_.push(r.slot, static_cast<int32_t>(r.pos), r.tok, want, r.embed_row1 > 0 ? r.embed_row1 - 1 : -1);
            if (want) {
                ++n_want;
                if (r.want_logits != STRATA_FAM_WANT_TOKEN) all_token = false;
            }
            if (r.verify != 0) {
                size_t k = 0;
                while (k < vw_.size() && vw_[k].slot != r.slot) ++k;
                if (k == vw_.size()) {
                    if (static_cast<int>(vw_.size()) >= max_verify_slots()) return fail("step: " + std::to_string(vw_.size() + 1) + " verify slots in one batch (the backend holds " + std::to_string(max_verify_slots()) + " snapshots, Cfg::max_verify_slots)");
                    VWin x; x.slot = r.slot; x.pos0 = r.pos; x.n = 0;
                    vw_.push_back(x);
                }
                vw_[k].pos0 = std::min(vw_[k].pos0, r.pos);
                ++vw_[k].n;
            }
        }
        sb_.img_embeds = b->embeds;
        sb_.capture_taps = b->want_taps != 0 && (!c_.draft_ok || c_.draft_ok());   // U-WRAP W6: the old `capture_taps = use_dspark && adl_drafts_ok()` (ink_serve.h:1539)
        // n_pass is not used: the pass count of a slot is set inside the backend by the adaptive loop (C11.md section 4, CU:359-380).
        for (const VWin& x : vw_) {   // ONE snapshot for each verify slot, before the pass
            c_.be->snapshot_slot(x.slot);
            Win w;
            w.pos0 = x.pos0;
            w.n = x.n;
            win_[static_cast<size_t>(x.slot)] = w;
        }
        const bool h1_now = c_.h1 && n_want > 0 && all_token;
        if (c_.h1) c_.be->h1_set(h1_now);
        const size_t V = static_cast<size_t>(vocab());
        lg_.resize(static_cast<size_t>(std::max(1, n_want)) * V);
        std::string e;
        if (!c_.be->forward_batch(sb_, n_want > 0 ? lg_.data() : nullptr, nullptr, e)) return fail("forward_batch: " + e);
        std::memset(out, 0, sizeof(*out));
        out->logits = lg_.data();
        out->n_logits = n_want;
        // taps: ONE OWNER (E34-FIX item 5, the rule is at the top of this file). The backend reads the tap rows inside forward_batch (capture_taps, set above from want_taps): that is the read.
        // The wrap gives the core a PRESENCE HANDLE: the tap rows exist (n_taps 1) and stay in the backend (tap_width 0, the row pointer is nullptr). The core loop needs the handle to keep the
        // drafter on (one_serve_draft.hpp:172: no tap rows = the slot is lost). The DSpark object (ink_one_dr.h, cb_observe) reads no row through it, so no row is read a second time.
        if (b->want_taps != 0) {
            out->taps.n_taps = 1;
            out->taps.tap_width = 0;
            out->taps.ptrs = kTapHandle;
        }
        if (h1_now) {
            tok_.assign(static_cast<size_t>(n_want), -1);
            fin_.assign(static_cast<size_t>(n_want), 1);
            for (int k = 0; k < n_want; ++k) {
                int32_t t = -1;
                bool fin = true;
                if (c_.be->h1_get(k, &t, &fin) && t >= 0) {
                    tok_[static_cast<size_t>(k)] = t;
                    fin_[static_cast<size_t>(k)] = fin ? 1 : 0;
                }
            }
            out->tok = tok_.data();
            out->finite = fin_.data();
        }
        return 0;
    }

    int do_commit(int slot, int n_keep) {
        if (!slot_ok(slot)) return fail("commit: slot " + std::to_string(slot) + " is out of range");
        Win& w = win_[static_cast<size_t>(slot)];
        if (w.n <= 0) return fail("commit: slot " + std::to_string(slot) + " has no verify window");
        if (n_keep < 0 || n_keep > w.n) return fail("commit: n_keep " + std::to_string(n_keep) + " is outside the window of " + std::to_string(w.n) + " rows");
        // The old loop rolls back only when a row is dropped (ink_serve.h:1442, :1515); with all rows kept it makes no call.
        if (n_keep < w.n) c_.be->rollback_slot(slot, static_cast<int>(w.pos0 + n_keep));
        w = Win();
        return 0;
    }

    // U-WRAP (RULING-ID3-UNITS.md 4.2 items 4 and 5): the fused calls. The window of a fused row = the anchor position and the count of tokens that came back: do_commit(slot, kept) then rolls the backend back
    // to anchor_pos + kept (the old call: ink_serve.h:1442). The backend wrote the tokens itself; the wrap takes no snapshot (the backend snapshots inside the fused call).
    int do_fused(int slot, int32_t anchor_tok, int64_t anchor_pos, const strata_dr_budget* budget, int32_t* emit, int cap, int* n_emit, int* n_drafted) {
        if (n_emit == nullptr || n_drafted == nullptr) return fail("fused_step: a NULL out argument");
        *n_emit = 0;
        *n_drafted = 0;
        if (!slot_ok(slot)) return fail("fused_step: slot " + std::to_string(slot) + " is out of range");
        if (anchor_pos < 0 || anchor_pos > INT32_MAX) return fail("fused_step: position " + std::to_string(static_cast<long long>(anchor_pos)) + " is out of range");
        if (budget == nullptr || emit == nullptr || cap < 1) return fail("fused_step: a bad budget, emit array or cap");
        if (!c_.draft_ok()) return 0;   // the core runs the plain pass (the old loop with use_dspark false)
        const int max_emit = std::min(cap, budget->max_depth + 1);
        int32_t buf[16] = {};
        int drafted = 0;
        std::string e;
        const int n = c_.be->dspark_spec_step_greedy(slot, anchor_tok, static_cast<int>(anchor_pos), max_emit, buf, &drafted, e);
        if (n < 0) return fail("dspark_spec_step_greedy: " + e);
        if (n > cap || n > 16) return fail("dspark_spec_step_greedy gave " + std::to_string(n) + " tokens for a cap of " + std::to_string(cap));
        for (int i = 0; i < n; ++i) emit[i] = buf[i];
        *n_emit = n;
        *n_drafted = drafted;
        if (n > 0) { Win w; w.pos0 = anchor_pos; w.n = n; win_[static_cast<size_t>(slot)] = w; }   // FUSED-WIN
        return 0;
    }

    int do_fused_forest(strata_fam_fused* rows, int n, int* n_run) {
        if (rows == nullptr || n_run == nullptr || n < 0) return fail("fused_forest: a bad argument");
        *n_run = 0;
        for (int i = 0; i < n; ++i) { rows[i].n_emit = 0; rows[i].n_drafted = 0; }
        if (n < 2 || n > 4 || !c_.draft_ok()) return 0;   // the backend takes at most 4 requests (ink_cuda_backend.cu:3076); the old test is ink_serve.h:1312
        ink2::InkBackend::InkForestReq rq[4];
        ink2::InkBackend::InkForestOut out[4];
        for (int i = 0; i < n; ++i) {
            if (!slot_ok(rows[i].slot)) return fail("fused_forest: slot " + std::to_string(rows[i].slot) + " is out of range");
            if (rows[i].anchor_pos < 0 || rows[i].anchor_pos > INT32_MAX) return fail("fused_forest: position " + std::to_string(static_cast<long long>(rows[i].anchor_pos)) + " is out of range");
            rq[i].slot = rows[i].slot;
            rq[i].anchor_tok = rows[i].anchor_tok;
            rq[i].anchor_pos = static_cast<int>(rows[i].anchor_pos);
            rq[i].max_emit = rows[i].max_emit;
        }
        std::string e;
        const int k = c_.be->msf_forest_step_greedy(rq, n, out, e);
        if (k < 0) return fail("msf_forest_step_greedy: " + e);
        if (k > n) return fail("msf_forest_step_greedy ran " + std::to_string(k) + " requests of " + std::to_string(n));
        for (int j = 0; j < k; ++j) {
            int r = -1;
            for (int i = 0; i < n; ++i) if (rows[i].slot == out[j].slot) { r = i; break; }
            if (r < 0) return fail("msf_forest_step_greedy gave a row for slot " + std::to_string(out[j].slot) + ", which is not a request");
            if (out[j].n_emit < 1 || out[j].n_emit > std::min(rows[r].max_emit, 16)) return fail("msf_forest_step_greedy gave " + std::to_string(out[j].n_emit) + " tokens for slot " + std::to_string(out[j].slot) + " (cap " + std::to_string(rows[r].max_emit) + ")");
            rows[r].n_emit = out[j].n_emit;
            rows[r].n_drafted = out[j].drafted;
            for (int i = 0; i < out[j].n_emit; ++i) rows[r].emit[i] = out[j].emitted[i];
            win_[static_cast<size_t>(rows[r].slot)] = Win{rows[r].anchor_pos, out[j].n_emit};   // FOREST-WIN
        }
        *n_run = k;
        return 0;
    }

    // ID3 U-WORK: the depth first, then the flag: the reserve hook (ink_e2.h e2_work_set, an admit) reads the probe inside the call. A request end calls no hook (ink_e2.h:296).
    void do_work(int slot, int on, int depth) {
        depth_ = depth < 0 ? 0 : depth;
        one_admit::work_tracker().set(slot, on != 0);
    }

    // ---- the trampolines of the port -------------------------------------------------------------------------------------------------------------
    static constexpr int kGuardRows = static_cast<int>(sizeof(ink_one_sizes::kInkSizesGuard) / sizeof(ink_one_sizes::kInkSizesGuard[0]));
    static Wrap* W(strata_family* f) { return static_cast<Wrap*>(f->self); }

    static int t_accepts(strata_family* f, const strata_one_facts* facts, char* why, size_t nwhy) {
        if (facts == nullptr) { std::snprintf(why, nwhy, "facts"); return 1; }
        for (int i = 0; i < kGuardRows; ++i) {   // the core guard, one row at a time: the first row that differs is named
            if (strata_one_guard(facts, &ink_one_sizes::kInkSizesGuard[i], 1, nullptr) > 0) {
                std::snprintf(why, nwhy, "%s", ink_one_sizes::kInkSizesGuard[i].key);
                return 1;
            }
        }
        double fr = 0.0;   // item 6: a forest round puts the verify rows of 2 or more slots in one step; the backend has one snapshot buffer. A data row that asks for it is refused at the start.
        if (strata_one_get_any(facts, "pair.draft.forest") != nullptr && strata_one_fact_dbl(facts, "pair.draft.forest", &fr) && fr > static_cast<double>(std::max(W(f)->max_verify_slots(), W(f)->c_.forest_slots))) {
            std::snprintf(why, nwhy, "pair.draft.forest");
            return 1;
        }
        return 0;
    }
    static int t_open(strata_family* f, const strata_reader* rd, char* why, size_t nwhy) { (void) rd; return W(f)->do_open(why, nwhy); }   // the file is read by the model file of the Cfg (reopen names it after a swap)
    static void t_close(strata_family* f) { if (W(f)->c_.be != nullptr) { W(f)->c_.be->unload_model(); W(f)->c_.be_ready = false; } }
    static void t_post_close_reset(strata_family* f) { if (W(f)->c_.be != nullptr) W(f)->c_.be->reset_device(); }
    // HS-3: guard the target geometry before reading its pack facts. No card allocation or change to the live model.
    static int t_probe_file(strata_family* f, const char* const* shards, int n_shards, strata_one_facts* out, char* why, size_t nwhy) {
        Wrap* w = W(f);
        if (shards == nullptr || n_shards < 1 || shards[0] == nullptr) { std::snprintf(why, nwhy, "no model file"); return -1; }
        if (n_shards != 1) { std::snprintf(why, nwhy, "%s", one_path_rule()); return -1; }   // HS3-S2: the file loader takes one path; a second path would be ignored
        ink2::InkModelFile tmp;   // local: the model file of the run is not touched
        std::string e;
        if (!w->c_.probe(shards[0], tmp, e)) { std::snprintf(why, nwhy, "%s", e.c_str()); return -1; }
        ink_one_sizes::rows(tmp, out);
        loader_rows(tmp, out);
        char row[128];
        row[0] = '\0';
        if (t_accepts(f, out, row, sizeof row) != 0) { std::snprintf(why, nwhy, "the file does not fit the compiled shape of this program: row %s", row[0] != '\0' ? row : "?"); return -1; }

        // A config-only callback has no file facts. InkModelFile::open always supplies a reader or an adapter.
        if (!tmp.rd.is_open() && !tmp.st_adapter && !tmp.gguf_adapter) return 0;
        const auto& dir = tmp.expert_directory();
        const auto& c = tmp.m.c;
        if (dir.size() != size_t(c.n_phys) * c.n_experts || tmp.dir_index_of.size() != dir.size()) {
            std::snprintf(why, nwhy, "incomplete expert directory");
            return -1;
        }
        // As in ink_pool_adapter.hpp, count each physical body once, independent of visit order and file padding.
        long long bytes = 0;
        for (int index : tmp.dir_index_of) {
            if (index < 0 || size_t(index) >= dir.size() || !dir[index].body_bytes) {
                std::snprintf(why, nwhy, "missing expert body");
                return -1;
            }
            const auto& body = dir[index];
            if (tmp.kind == ink2::ModelSourceKind::Strata) {
                const auto size = tmp.rd.header().sections[4].byte_length;
                if (body.body_offset > size || body.body_bytes > size - body.body_offset) {
                    std::snprintf(why, nwhy, "expert body outside section 4");
                    return -1;
                }
            }
            bytes += body.body_bytes;
        }
        char gb[32];
        std::snprintf(gb, sizeof gb, "%.17g", double(bytes) / (1ULL << 30));
        strata_one_set_num(out, "m.expert_bytes", bytes);
        strata_one_set(out, "m.experts_gb", gb);
        ink_one_params::format_rows(tmp, out, strata_one_set);
        return 0;
    }
    static const strata_fam_state* t_spec(strata_family* f, int* n) {
        *n = static_cast<int>(W(f)->spec_.size());
        return W(f)->spec_.data();
    }
    static int t_slot_open(strata_family* f, int slot) { return W(f)->do_slot_open(slot); }
    static void t_slot_reset(strata_family* f, int slot) {
        Wrap* w = W(f);
        if (!w->slot_ok(slot)) return;
        w->c_.be->reset_slot(slot);
        w->win_[static_cast<size_t>(slot)] = Win();
    }
    static void t_work(strata_family* f, int slot, int on, int depth) { W(f)->do_work(slot, on, depth); }
    static int t_step(strata_family* f, const strata_fam_batch* b, strata_fam_out* out) { return W(f)->do_step(b, out); }
    static int t_commit(strata_family* f, int slot, int n_keep) { return W(f)->do_commit(slot, n_keep); }
    static int t_fused(strata_family* f, int slot, int32_t anchor_tok, int64_t anchor_pos, const strata_dr_budget* budget, int32_t* emit, int cap, int* n_emit, int* n_drafted) {
        return W(f)->do_fused(slot, anchor_tok, anchor_pos, budget, emit, cap, n_emit, n_drafted);
    }
    static int t_fused_forest(strata_family* f, strata_fam_fused* rows, int n, int* n_run) { return W(f)->do_fused_forest(rows, n, n_run); }
    static int t_save(strata_family* f, int slot, int64_t pos, void*) {   // the image stays in the backend
        Wrap* w = W(f);
        if (!w->slot_ok(slot) || pos < 0 || pos > INT32_MAX) return -1;
        return w->c_.be->save_prompt_checkpoint(slot, static_cast<int>(pos)) ? 0 : -1;
    }
    static int t_restore(strata_family* f, int slot, int64_t pos, const void*) {
        Wrap* w = W(f);
        if (!w->slot_ok(slot) || pos < 0 || pos > INT32_MAX) return -1;
        return w->c_.be->restore_prompt_checkpoint(slot, static_cast<int>(pos)) ? 0 : -1;
    }
    static ink2::InkBackend::ExpertPort* exp_port(strata_family* f) { return &W(f)->c_.experts; }
    static const strata_fam_expert_row* t_experts(strata_family* f, int* n, strata_fam_expert_copy* c) {
        return ink2::ExpertPortBind<&Wrap::exp_port, true>::table(f, n, c);
    }
    static int  t_kv_step(strata_family* f, int64_t pos_max, int batch_m) {
        const auto& kv = W(f)->c_.kv_ops;
        return kv.on_step ? kv.on_step(pos_max, batch_m) : 0;
    }
    static void t_kv_reset(strata_family* f, int slot, int other_live) {
        const auto& kv = W(f)->c_.kv_ops;
        if (kv.on_reset) kv.on_reset(slot, other_live);
    }
    static void t_kv_note(strata_family* f, int slot, int64_t pos) {
        const auto& kv = W(f)->c_.kv_ops;
        if (kv.note_pos) kv.note_pos(slot, pos);
    }
    static void t_kv_hint(strata_family* f, int rem_tokens) {
        const auto& kv = W(f)->c_.kv_ops;
        if (kv.read_hint) kv.read_hint(rem_tokens);
    }
    static int t_kv_pool_hooks(strata_family* f, int64_t (*rec)(void*, int64_t), int64_t (*prom)(void*, uint64_t), int64_t (*stat)(void*, int), void* ctx) {
        const auto& kv = W(f)->c_.kv_ops;
        return kv.set_pool_hooks ? kv.set_pool_hooks(rec, prom, stat, ctx) : 0;
    }
    static int t_kv_hooks_held(strata_family* f) {   // FIX-INK-POOL17 item 3
        const auto& kv = W(f)->c_.kv_ops;
        return (!kv.armed || kv.armed()) ? 1 : 0;
    }

    Cfg c_;
    strata_family fam_;
    strata_fam_kv_ops kv_ops_tbl_{};
    std::vector<strata_fam_state> spec_;
    std::vector<Win> win_;
    std::vector<VWin> vw_;
    ink2::StepBatch sb_;
    std::vector<float> lg_;
    std::vector<int32_t> tok_;
    std::vector<uint8_t> fin_;
    std::string err_;
    int depth_ = 0;   // ID3 U-WORK: the queue depth of the last work call; the probe of the backend returns it
};

}  // namespace ink_one_port
