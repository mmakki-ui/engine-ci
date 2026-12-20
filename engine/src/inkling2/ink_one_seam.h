// ink_one_seam.h - unit U2 I-SEAM (RULING-GENERATE-ILOOP.md 2.2 and 2.3 row U2, step I-LOOP): the SEAM between the Inkling2 main (ink_main.cpp) and the ONE main (src/one/one_main.cpp).
// ASD-STE100. Host code. Header only. Always active (INK_ONE_BIN / old loop retired).
// Design: desk/qwen4/plan/e1/ONE-PAGE-CORE-DESIGN.md row I-LOOP (:98). The file holds no slot table, no step loop, no sampler, no parser, no scheduler, no KV pool and no loader: it only
// FILLS the Cfg of the wrap (ink_one_port.h), SETS the data rows of the core in memory (strata_family::boot_facts), gives the 3 build symbols of one_main.cpp and BINDS the backend calls to the core hooks.
//
// What the seam does, in the order of the start of ink_main.cpp:
//   1. apply (ink_one_hub), the backend object, mf.open: as before (ink_main.cpp).
//   2. Seam::start(): the pair rows (STRATA_ONE_PROFILE + STRATA_ONE_PAIR) are read ONE time (strata_op_pair_facts); the 9 serve rows go to the core table (serve_rows_set);
//      backend.init; read chunk check; kv_dtype log; sched_rows_from; Cfg & Wrap; boot_facts filled in memory with loader rows and sched/forest rows.
//   3. ink_one_hub::strict_after_load().
//   4. Seam::run_main(): model_facts_base and the argument list go to strata_one_main (one_main.cpp); boot_facts supplies the loader and effective sched/forest overrides in memory (no scratch files).
// The 3 symbols of the build (one_main.cpp:49-51; the macro INK_ONE_SEAM_SYMBOLS in ONE translation unit defines them):
//   strata_one_family       the family port = the wrap of the active seam
//   strata_one_open_reader  an INERT handle (see open_reader): the model file was opened by InkModelFile (ink_manifest.h) before; the wrap reads no byte through the handle (ink_one_port.h t_open)
//   strata_one_dev_read     what the card has now: BackendStats / vram_free_mib of the backend (AdmitIn::free_b, v_clean_b) and the pool room
#pragma once

#include <algorithm>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "ink_df2_st.h"   // the header and the tensor plan of a DFlash2 file: the check of the drafter swap before the drain (the format of the file is the family's)
#include "ink_one_port.h"
#include "ink_trace.h"
#include "ink_one_dr.h"
#include "ink_one_gate.h"
#include "ink_one_family.h"
#include "../one/core/one_core.hpp"
#include "../one/core/one_params.hpp"
#include "strata/core/vmm.hpp"
#include "../one/core/one_admit.hpp"
#include "../one/core/one_huge.hpp"   // one_pin_total() in Seam::start
#include "../one/core/one_serve.hpp"
#include "../one/core/one_serve_draft.hpp"
#include "../one/core/one_serve_keep.hpp"

// The ONE main (src/one/one_main.cpp:282). The build links it with STRATA_ONE_NO_MAIN.
int strata_one_main(int argc, char** argv);

namespace ink_one_seam {

namespace sv = strata::one::serve;

// ---- 1. the rows --------------------------------------------------------------------------------------------------------------------------------------

// The card token lever (ink/h1). The ONE source is the row pair.serve.card_tok (0 or 1; one_main.cpp:132 reads the same row for StepConfig::card_tok). The adaptive loop (INK_ADL, adl) runs
// its own rounds of the card, so h1 is false there (ink_serve.h:1613). 0: ok (*h1 set). -1: the row is not 0 or 1 (why names the row). A row that is not there reads 0 (off).
inline int h1_from_rows(const strata_one_facts* f, bool adl, bool* h1, std::string* why) {
    *h1 = false;
    const char* t = f != nullptr ? strata_one_get_any(f, "pair.serve.card_tok") : nullptr;
    if (t == nullptr) return 0;
    double d = 0.0;
    if (!strata_one_fact_dbl(f, "pair.serve.card_tok", &d) || (d != 0.0 && d != 1.0)) {
        if (why != nullptr) *why = std::string("the row pair.serve.card_tok is \"") + t + "\", not 0 or 1";
        return -1;
    }
    *h1 = (d == 1.0) && !adl;
    return 0;
}

// The read chunk that the one main will use (unit U8, ILOOP-GROUP-r0-opus 1 (c)): the switch STRATA_ONE_READ_CHUNK (a whole number 1 .. 1048576), else the row pair.serve.read_chunk. This is the
// order of one_main.cpp (read_chunk_switch and the table row). 0 = neither is there: the core then reads the model row m.reserve.m_forest_cap, which the seam does not hold (no check). A bad text of the
// switch gives 0 here: the one main faults on it by itself. *src names the source for the fault text.
inline int core_read_chunk(const strata_one_facts* f, std::string* src) {
    const char* v = strata_one_env("STRATA_ONE_READ_CHUNK");
    if (v != nullptr && v[0] != '\0') {
        char* end = nullptr;
        const long n = std::strtol(v, &end, 10);
        if (end != v && *end == '\0' && n >= 1 && n <= 1048576) { *src = "the switch STRATA_ONE_READ_CHUNK"; return static_cast<int>(n); }
        return 0;
    }
    double d = 0.0;
    if (f != nullptr && strata_one_fact_dbl(f, "pair.serve.read_chunk", &d) && d >= 1.0 && d <= 1048576.0) { *src = "the row pair.serve.read_chunk"; return static_cast<int>(d); }
    return 0;
}

// The pair rows of the run: the keys "pair.<key>" of the file that STRATA_ONE_PAIR names (the same reader as the core: strata_op_pair_facts). profile and pair NULL: the environment names them.
// 0: ok. -1: a name is missing or the file cannot be read (why says it). The caller frees `out` with strata_one_facts_free.
inline int load_pair_rows(const char* profile, const char* pair, strata_one_facts* out, std::string* why) {
    std::memset(out, 0, sizeof(*out));
    if (profile == nullptr) profile = strata_one_env("STRATA_ONE_PROFILE");
    if (pair == nullptr) pair = strata_one_env("STRATA_ONE_PAIR");
    if (profile == nullptr || pair == nullptr || *profile == '\0' || *pair == '\0') {
        if (why != nullptr) *why = "STRATA_ONE_PROFILE and STRATA_ONE_PAIR must name the data files of the one core";
        return -1;
    }
    if (strata_op_pair_facts(out, profile, pair, stderr) != 0) {
        if (why != nullptr) *why = std::string("the pair file cannot be read: ") + pair;
        return -1;
    }
    return 0;
}

// ---- 1b. the serial slice rows (unit U14 I-SER, RULING-L-DPSSER.md section 3) -------------------------------------------------------------------

// The 2 rows that the plan hook of the one main reads (U13 SchedPlan, one_main.cpp table): pair.sched.ser (0 or 1) and pair.sched.ser_slice (steps of a slice, 0 = to the end of the request).
// The effective value is a fact of the START, not a constant: ser is 1 exactly when the old loop would run its serial slice, and that is the test of ink_serve.h:1090:
//     ink_trace::dpsser() && !backend.msf_active() && P > 1
// With these 3 facts true the CUDA backend has put all sessions on ONE card slot (ink_cuda_backend.cu:214) and refuses a step of 2 sessions (:1254) or of a session that is not bound (:1255).
// The data row pair.sched.ser in the pair file is the POLICY of the pair (CARRIED: ink_one_sched.h:26, :33 and :46, auto_ser 1): 1 = the serial slice is allowed. A backend in the one-slot form with no policy 1
// is a start fault that names the row (and not a fatal GPU error at the first step). The data row pair.sched.ser_slice is the default of the slice length (CARRIED: INK_DPSSER_SLICE unset = 0, ink_trace.h:1124);
// the switch INK_DPSSER_SLICE wins when it is above 0 (the old rule: ink_serve.h:1092 reads ink_trace::dpsser_slice()).
// U-WRAP (RULING-ID3-UNITS.md 4.2 item 2): with the backend MSF active the seam also gives the 2 rows of the K cap and of the forest. Both are written ONLY when msf is true.
//     keep   = the most active slots of a pass (the row pair.sched.keep): msf2 ? K : P  (the old K cap runs only with MSF2: ink_serve.h:1154)
//     forest = the size of the forest (the row pair.draft.forest): min(P, K)  (ink_serve.h:1278: with or without MSF2); K = ink_trace::msf_k() (ink_trace.h:2276)
struct SchedRows {
    int ser = 0;     // the value of the row pair.sched.ser that the core gets
    int slice = 0;   // the value of the row pair.sched.ser_slice that the core gets
    int keep = 0;    // the value of the row pair.sched.keep (0 with MSF off: no row)
    int forest = 0;  // the value of the row pair.draft.forest (0 with MSF off: no row)
    bool msf = false;  // the backend MSF is active: the 2 rows above are written
};

// dpsser_on, slice_switch, msf_active and parallel are the 4 facts of the start (the caller reads the switches and the backend); msf2_on and msf_k are the 2 facts of the K cap (U-WRAP). f = the pair rows of the run.
// 0: ok (*out set). -1: the one-slot form needs the policy row 1, or a row is not a whole number (why names the row).
inline int sched_rows_from(const strata_one_facts* f, bool dpsser_on, int slice_switch, bool msf_active, int parallel, bool msf2_on, int msf_k, SchedRows* out, std::string* why) {
    *out = SchedRows();
    double pol = 0.0, sl = 0.0;
    const char* tp = f != nullptr ? strata_one_get_any(f, "pair.sched.ser") : nullptr;
    const char* ts = f != nullptr ? strata_one_get_any(f, "pair.sched.ser_slice") : nullptr;
    if (tp != nullptr && (!strata_one_fact_dbl(f, "pair.sched.ser", &pol) || (pol != 0.0 && pol != 1.0))) {
        if (why != nullptr) *why = std::string("the row pair.sched.ser is \"") + tp + "\", not 0 or 1";
        return -1;
    }
    if (ts != nullptr && (!strata_one_fact_dbl(f, "pair.sched.ser_slice", &sl) || sl < 0.0 || sl > 2147483647.0 || sl != static_cast<double>(static_cast<long long>(sl)))) {
        if (why != nullptr) *why = std::string("the row pair.sched.ser_slice is \"") + ts + "\", not a whole number 0 and above";
        return -1;
    }
    out->msf = msf_active;
    if (msf_active) { out->keep = msf2_on ? msf_k : parallel; out->forest = std::min(parallel, msf_k); }   // U-WRAP: the effective rows of the MSF forest
    if (!(dpsser_on && !msf_active && parallel > 1)) return 0;   // the old test is false: the parent loop (a joint step), the core gets ser 0
    if (pol != 1.0) {
        if (why != nullptr) *why = std::string("the backend runs ") + std::to_string(parallel) + " sessions on one card slot (INK_DPSSER=1, MSF off) and refuses a step of two sessions; the core needs the row pair.sched.ser 1 for the serial slice, and the row is " +
                                   (tp != nullptr ? std::string("\"") + tp + "\"" : std::string("not there"));
        return -1;
    }
    out->ser = 1;
    out->slice = slice_switch > 0 ? slice_switch : static_cast<int>(sl);
    return 0;
}

// Fill the in-memory boot facts overlay (no temp .facts or .pair files): loader rows (m.eos_token_id, m.eot_token_id) plus the effective sched/forest rows.
inline void fill_boot_facts(const ink2::InkModelFile& mf, const SchedRows& r, strata_one_facts* out, bool draft_on = true) {
    strata_one_facts_free(out);
    std::memset(out, 0, sizeof(*out));
    ink_one_port::loader_rows(mf, out);
    strata_one_set(out, "m.drafter.kind", ink_one_family::active_drafter_kind(mf.m.dspark.present, draft_on));
    strata_one_set_num(out, "pair.sched.ser", r.ser);
    strata_one_set_num(out, "pair.sched.ser_slice", r.slice);
    if (r.msf) {
        strata_one_set_num(out, "pair.sched.keep", r.keep);
        strata_one_set_num(out, "pair.draft.forest", r.forest);
    }
}

// ---- 3. shared starts moved to core Keep + ParkStore (KEEP-ONE stage 4, Ruling AL.1 C2, AL.4; retired PfxShare) ------------------------------------

// ---- 4. the seam ------------------------------------------------------------------------------------------------------------------------------------

// What the caller (ink_main.cpp, unit U4) gives. The pointers must live for the whole run.
struct Start {
    ink2::InkBackend* be = nullptr;
    ink2::InkModelFile* mf = nullptr;
    ink2::BackendOpts opts;          // as ink_main.cpp gives them to backend.init (opts.parallel = the slots, opts.max_ctx = the context)
    int max_ctx = 0;                 // the context of a slot; 0 = opts.max_ctx
    bool adl = false;                // ink_trace::adl()
    bool swap_drafter_on = false;    // ink_trace::swap(): SWAP_DRAFTER is a command (INK_SWAP=1)
    bool draft_on = false;           // cfg.draft_mode != "off": the text of SWAPOK model (old ink_serve.h:1000-1005)
    const char* profile = nullptr;   // NULL: STRATA_ONE_PROFILE
    const char* pair = nullptr;      // NULL: STRATA_ONE_PAIR
    std::string model_facts_base;    // the base file of --model-facts: data/one/gen/ink.model-facts.txt (write_model_facts adds the 2 rows of the loader)
    int max_verify_slots = 0;        // 0 = ink_one_port::kMaxVerifySlots (1, the real backend). Above 1 only for a backend with one snapshot buffer for each slot.
    // The swap of the model (HS-3) reads and opens files. The CALLER gives the 3 calls (ink_main.cpp), so this header links no file loader:
    //   model_open   mf.open(path, err, false, bopts.dspark_path)   open the file of the swap in the model file object that the backend reads
    //   model_close  mf.close()                                       close the old file first
    //   model_probe  a local object: out.open(path, err, false, bopts.dspark_path)   read the manifest of a file that may load next. It changes no object of the run and uses no card memory.
    // With no model_probe the family has no probe_file (the facts of a swap come from the line, and a wrong file is refused after the drain, with a rollback).
    std::function<bool(const std::string& path, std::string& err)> model_open;
    std::function<void()> model_close;
    std::function<bool(const std::string& path, ink2::InkModelFile& out, std::string& err)> model_probe;
};

class Seam {
public:
    Seam() = default;
    Seam(const Seam&) = delete;
    Seam& operator=(const Seam&) = delete;

    // SWAPMOD-INIT (INT-17D option a): binary L has no model-swap switch (ink_trace.h:2322 returns true unconditionally).
    // Note INK_SWAP_MODEL once at the start of the binary L swap path, accept 0 (noted no-op keeping always-on) or 1
    // (matches always-on), fault on any other value, and record the equivalence in STATE.
    static int note_swap_model_row(std::string* why) {
        strata_one_read_note("INK_SWAP_MODEL");
        const char* v = strata_one_params_active() ? strata_one_params_get("INK_SWAP_MODEL") : strata_one_env("INK_SWAP_MODEL");
        const bool is_set = v != nullptr && *v != '\0';
        const bool is_one = is_set && std::strcmp(v, "1") == 0;
        const bool is_zero = is_set && std::strcmp(v, "0") == 0;
        if (is_set && !is_one && !is_zero) {
            if (why != nullptr) *why = std::string("INK_SWAP_MODEL=") + v + " is not 0 or 1";
            return -1;
        }
        if (is_zero) {
            std::fprintf(stderr, "[ink-seam] INK_SWAP_MODEL=0 is a no-op in binary L (model swap is always on)\n");
            std::fflush(stderr);
        }
        strata_one_state_group_via("swap_model");
        strata_one_state_num("swap_model", "always_on", 1);
        strata_one_state_str("swap_model", "row", !is_set ? "unset" : (is_one ? "1" : "0"));
        strata_one_state_str("swap_model", "equals_always_on", is_one ? "1" : "0");
        if (is_zero) strata_one_state_num("swap_model", "noop", 1);
        return 0;
    }

    // Steps 2 of the header text: the rows, the serve rows, backend.init, the Cfg, the wrap. 0 = ok; -1: why says it (the caller writes the fault line and exits 2).
    int start(const Start& s, std::string* why) {
        st_ = s;
        if (note_swap_model_row(why) != 0) return -1;
        if (st_.be == nullptr || st_.mf == nullptr) { if (why != nullptr) *why = "the seam needs a backend and a model file"; return -1; }
        if (load_pair_rows(st_.profile, st_.pair, &rows_, why) != 0) return -1;
        have_rows_ = true;
        if (ink_one_port::serve_rows_from_pair(&rows_, why) != 0) return -1;   // F1: the 9 rows, the name of the first one that is missing
        bool h1 = false;
        if (h1_from_rows(&rows_, st_.adl, &h1, why) != 0) return -1;
        // HS3-B1: the card state BEFORE the load (the boot baseline of the swap rows): the one main reads it from the family (boot_set, core/one_family.hpp), not from the card after this init.
        // Order: this read, then init (the load: the model takes video memory, the E2 arena books into the pin ledger), then ink_main.cpp calls run_main and the main starts.
        one_admit::AdmitIn boot_in;
        int64_t boot_room = 0;
        std::string boot_w;
        const bool boot_ok = dev_read(&boot_in, &boot_room, &boot_w);
        const long long boot_pin = static_cast<long long>(one_pin_total());
        std::string e;
        {
            int slots_max = ONE_POOL_SLOTS_PARENT;
            if (const char* smv = strata_one_get_any(&rows_, "pair.pool.slots_max")) {
                strata_oc_facts pf;
                strata_oc_facts_init(&pf);
                strata_oc_set(&pf, "pair.pool.slots_max", smv);
                (void)one_pool_slots_allowed(&pf, ONE_POOL_SLOTS_PARENT, &slots_max, nullptr);
                strata_oc_facts_free(&pf);
            }
            st_.opts.core_expert_pool = (one_pool_start_n(strata_one_env("STRATA_ONE_PLACE_POOL"),
                                                          strata_one_env("STRATA_ONE_PLACE_POOL_MIN_MIB"),
                                                          std::max(1, st_.opts.parallel), slots_max,
                                                          strata::core::vmm_available() ? 1 : 0, 1536, nullptr) == ONE_POOL_ELASTIC);
        }
        if (!st_.be->init(*st_.mf, st_.opts, e)) { if (why != nullptr) *why = "init: " + e; return -1; }
        // U8, U8-B: the backend sizes its card buffers from the chunk that its runner gets at init, not from opts.chunk (ink_cuda_backend.cu, eff_chunk: under MSF2 it can be below opts.chunk, with the run
        // width above it). The runner gives that value to the core (one_sched_run_chunk_ref, ink_runner.cuh), so it is known only after init; 0 = the backend gives none: opts.chunk.
        // A core read chunk above it is a start fault before the first step.
        std::string chunk_src;
        const int core_chunk = core_read_chunk(&rows_, &chunk_src);
        const int run_chunk = one_sched_run_chunk_ref();
        const int be_chunk = run_chunk > 0 ? run_chunk : st_.opts.chunk;
        if (core_chunk > be_chunk) {
            if (why != nullptr) *why = "the read chunk of the core is " + std::to_string(core_chunk) + " (" + chunk_src + "), above the chunk of the backend " + std::to_string(be_chunk) +
                                       " (after init; BackendOpts::chunk, --chunk gives " + std::to_string(st_.opts.chunk) + "; under MSF2 INK_MSF2_CHUNK or INK_MSF2_E2ZERO can lower it): "
                                       "the backend sizes its card buffers from it; lower the row or the switch, or raise the chunk of the backend";
            return -1;
        }
        // U8: the kit (b3a_gate.py pair_info) reads the KV format of a leg with re.search(r"kv_dtype=(\w+)", leg.log + the .err files). The old loop prints it in its INFO line (ink_serve.h:543); the core INFO line stays one dialect.
        std::fprintf(stderr, "[ink-seam] kv_dtype=%s\n", ink2::kv_dtype_name(st_.be->stats().kv_dtype));
        std::fflush(stderr);
        // The context of a slot is read AFTER init: a backend knows its effective context only then (the CUDA backend gives 0 before init; --kv auto or a pool can make it smaller than --max-context).
        // The rule of the old loop (ink_serve.h:534) and of the swap of the model (the one main opens the family again, Wrap::do_open): the effective context if it is above 0, else the value of the caller. It sets kv_slot_bytes, Cfg::max_ctx and so --max-context.
        // U14 I-SER: the rows of the serial slice are read AFTER init: the backend knows msf_active() only then (ink_cuda_backend.cu:581). A start fault here is before the first step.
        if (sched_rows_from(&rows_, ink_trace::dpsser(), ink_trace::dpsser_slice(), st_.be->msf_active(), st_.opts.parallel, ink_trace::msf2(), ink_trace::msf_k(), &sched_, why) != 0) return -1;
        const int eff = st_.be->effective_max_ctx();
        const int ctx = eff > 0 ? eff : (st_.max_ctx > 0 ? st_.max_ctx : st_.opts.max_ctx);
        ink_one_port::Cfg c;
        c.be = st_.be;
        c.model = st_.mf;
        c.opts = st_.opts;
        c.max_ctx = eff > 0 ? eff : st_.max_ctx;
        c.kv_slot_bytes = static_cast<uint64_t>(st_.be->kv_bytes_per_position()) * static_cast<uint64_t>(std::max(ctx, 0));
        c.h1 = h1;
        c.max_verify_slots = st_.max_verify_slots > 0 ? st_.max_verify_slots : static_cast<int>(ink_one_port::kMaxVerifySlots);
        c.be_ready = true;
        c.forest_slots = sched_.forest;   // U-WRAP: the fused forest call holds at most this many slots (0 with MSF off)
        // U-WRAP: the old test use_dspark && adl_drafts_ok() (ink_serve.h:509, :1312, :1383); the adaptive loop changes the last input at run time, so the lambda reads it at each call
        c.draft_ok = [this]() {
            return st_.draft_on && (st_.be->df2_ready() || (st_.mf->m.dspark.present && st_.be->dspark_ready())) &&
                   ink_trace::adl_drafts_ok();
        };
        // HS-3: the 2 calls of the model swap that need a file. reopen: the open of the family after a close (the old file closes, the file of the swap opens). probe: the rows of a file, no change of the run.
        if (st_.model_open && st_.model_close) c.reopen = [this](std::string& err) { return reopen(err); };
        c.probe = st_.model_probe;
        if (st_.be != nullptr) (void) st_.be->expert_port(c.experts);
        if (st_.be != nullptr) (void) st_.be->kv_ops_port(c.kv_ops);
        cfg_ = c;
        wrap_.reset(new ink_one_port::Wrap(c));
        if (boot_ok) { strata_family* fm = wrap_->family(); fm->boot_set = 1; fm->boot_free_mib = static_cast<long long>(boot_in.free_b / 1048576); fm->boot_pin_b = boot_pin; }   // HS3-B1: a failed read leaves boot_set 0: the main reads the card itself
        fill_boot_facts(*st_.mf, sched_, &boot_facts_, st_.draft_on);
        wrap_->family()->boot_facts = &boot_facts_;
        wrap_->family()->serve_bind = &Seam::serve_bind;   // the ONE hook of the family port (RULING-ISEAM-HOLES 1.2 item 7)
        active_slot() = this;
        return 0;
    }
    ~Seam() {
        if (dspark_) dspark_->close();
        if (active_slot() == this) active_slot() = nullptr;
        strata_one_facts_free(&boot_facts_);
        if (have_rows_) strata_one_facts_free(&rows_);
    }

    const ink_one_port::Cfg& cfg() const { return cfg_; }
    ink_one_port::Wrap* wrap() { return wrap_.get(); }
    strata_family* family() { return wrap_ ? wrap_->family() : nullptr; }
    const strata_one_facts* pair_rows() const { return &rows_; }
    const strata_one_facts* boot_facts() const { return &boot_facts_; }
    const SchedRows& sched_rows() const { return sched_; }   // U14: the effective rows of the serial slice (set by start)

    // The argument list of strata_one_main (one_main.cpp:61 parse_args): the shards of the model file, model_facts_base, the slots and the context.
    // The data files of the core (profile, pc, pair) go through the environment; loader and sched rows go through strata_family::boot_facts in memory.
    std::vector<std::string> main_args(const std::vector<std::string>& shards, const std::string& facts_file, const std::vector<std::string>& extra = std::vector<std::string>()) const {
        std::vector<std::string> a;
        a.push_back("strata-one");
        for (const std::string& sh : shards) { a.push_back("--model"); a.push_back(sh); }
        a.push_back("--model-facts");
        a.push_back(facts_file);
        a.push_back("--max-slots");
        a.push_back(std::to_string(std::max(1, st_.opts.parallel)));
        a.push_back("--max-context");
        a.push_back(std::to_string(cfg_.max_ctx > 0 ? cfg_.max_ctx : st_.opts.max_ctx));
        for (const std::string& x : extra) a.push_back(x);   // the flags of the one main that the caller adds (--check in the host test)
        return a;
    }

    // Step 4 of the header text: call the ONE main with model_facts_base (no scratch .facts or .pair temp files). The result is the exit code of the main.
    int run_main(const std::vector<std::string>& shards, const std::vector<std::string>& extra = std::vector<std::string>()) {
        if (st_.pair != nullptr && *st_.pair != '\0') (void) setenv("STRATA_ONE_PAIR", st_.pair, 1);
        std::vector<std::string> a = main_args(shards, st_.model_facts_base, extra);
        std::vector<char*> av;
        for (std::string& x : a) av.push_back(&x[0]);
        av.push_back(nullptr);
        return strata_one_main(static_cast<int>(a.size()), av.data());
    }

    // The bind (rows 24 to 27, 32, 34, 36, 37): the core Keep and Draft objects get the backend calls. The caller is the port call serve_bind (below), which the one main calls one time.
    void bind(sv::Keep& keep, sv::Draft& draft) {
        bind_keep(keep);
        bind_draft(draft);
    }
    // The port call serve_bind (core/one_family.hpp): the function that Seam::start sets on the family of the wrap. keep and draft are the objects of one_main.cpp (strata::one::serve::Keep and Draft).
    // 0 = bound. -1 = the call is not for this seam (no seam, or the family is not the family of the active seam), or keep or draft is NULL: why says it, the core exits 2.
    static int serve_bind(strata_family* f, void* keep, void* draft, char* why, size_t nwhy) {
        Seam* s = active();
        const char* e = nullptr;
        if (keep == nullptr || draft == nullptr) e = "keep or draft is NULL";
        else if (s == nullptr) e = "no active seam";
        else if (s->family() != f) e = "the family is not the family of the active seam";
        if (e != nullptr) {
            if (why != nullptr && nwhy > 0) std::snprintf(why, nwhy, "%s", e);
            return -1;
        }
        s->bind(*static_cast<sv::Keep*>(keep), *static_cast<sv::Draft*>(draft));
        return 0;
    }
    void bind_draft(sv::Draft& draft) {
        if (dspark_) { dspark_->close(); dspark_.reset(); }   // HS-3: serve_bind runs again after each model swap (the main did draft.clear): the old object goes before the new one is made
        sv::DraftHooks h;
        wrap_->draft_hooks(h);
        draft.hooks.bind = h.bind;
        draft.hooks.ready = h.ready;
        draft.hooks.resident = h.resident;
        draft.hooks.read_end = h.read_end;   // prepare and commit stay as one_main.cpp set them (the block table of a paged family)
        if (draft.on && st_.draft_on && st_.be && st_.mf) {
            strata_dr_cfg cfg;
            if (strata_dr_cfg_load(&cfg, nullptr) == 0 && cfg.active) {
                bool want_ds = false, want_df2 = false;
                for (int i = 0; i < cfg.n_kinds; ++i) {
                    if (std::strcmp(cfg.kinds[i], "dspark") == 0) want_ds = true;
                    if (std::strcmp(cfg.kinds[i], "dflash2") == 0) want_df2 = true;
                }
                // The fused backend chooses one tree. A loaded DF2 holds DSpark
                // even when the manifest also contains classic drafter weights.
                if (st_.be->df2_ready()) {
                    if (want_df2) {
                        draft.fused_kind = "dflash2";
                        draft.family_live = [this]() { return st_.be->df2_ready(); };
                    }
                } else if (want_ds && st_.be->dspark_ready() && st_.mf->m.dspark.present) {
                    ds_adapter_.be = st_.be;
                    strata_dr_target dt;
                    std::memset(&dt, 0, sizeof dt);
                    dt.engine = "ink";
                    dt.vocab_size = st_.mf->m.c.vocab_unpadded;
                    dt.hidden_size = st_.mf->m.c.hidden;
                    dt.n_taps = 1;
                    dt.tap_ids[0] = 0;
                    dt.max_slots = std::max(1, st_.opts.parallel);
                    dt.max_tree_nodes = std::max(8, draft.cfg.max_draft + 1);
                    dt.max_tree_depth = 7;
                    dt.verify_exact = 1;
                    dspark_.reset(new ink_one_dr::DSpark<BeDsAdapter, BeDsTapPtrs>());
                    if (dspark_->open_dspark(ds_adapter_, dt, &rows_)) {
                        if (draft.cfg.tap_elem_bytes < 1) draft.cfg.tap_elem_bytes = static_cast<int>(sizeof(uint16_t));
                        draft.add(&dspark_->port, nullptr, "dspark");
                        draft.fused_kind = "dspark";
                        draft.family_live = [this]() {
                            return st_.be->dspark_ready() && !st_.be->df2_ready() && st_.mf->m.dspark.present;
                        };
                    } else {
                        dspark_.reset();
                    }
                }
            }
        }
    }
    void bind_keep(sv::Keep& keep) {
        // KEEP-ONE stage 4 (Ruling AL.4, AN.2 item 6; KEEPREVIEW H5, O-07.4, O-08.1): bind Wrap::park_port() as state transport only; one_main.cpp is the single core bind point for bind_park_share (zero duplicate, zero budget literal).
        sv::ParkConfig pcfg;   // ram_bytes=0, dir="": disk/RAM conversation park stays off (pilot); port is bound for core C2 shared starts
        (void) keep.park.start(wrap_->park_port(), pcfg, nullptr, stderr);
        // The old rule for the adaptive loop (ink_serve.h:752, :787; RULING-ISEAM-HOLES 3.2 item 4): with INK_ADL the shared start is off.
        if (st_.adl) {
            keep.cfg.pfx_step = 0;
            keep.cfg.pfx_keep_max = 0;
            keep.cfg.pfx_budget_b = 0;
        }
        // The swap calls of the drafter (one_serve_keep.hpp:319 begin_*, :321 run_*). A call that is not set switches that swap off (the line is "unknown command"): so only the command that the switch names.
        // The swap of the model has no call here: the one main sets it for every family (HS-3).
        if (st_.swap_drafter_on) {
            keep.swap.begin_drafter = [this](const std::string& line, bool already_pending, std::string& err) { return begin_drafter(line, already_pending, err); };
            keep.swap.run_drafter = [this](double drain_ms, std::string& text) { return run_drafter(drain_ms, text); };
        }
    }

    // ---- the swap of the drafter (the wire form is the one of the core: SWAP_DRAFTER <path> [id=<tag>]; the caller checked the digest) ----
    bool begin_drafter(const std::string& line, bool already_pending, std::string& err) {
        if (already_pending) { err = "busy: drafter swap already pending"; return false; }
        strata::one::proto::ParsedSwap ps;
        if (!strata::one::proto::parse_swap_cmd(line, ps, err)) return false;
        if (ps.paths.size() != 1 || ps.paths[0] == "off") { err = "bad_args: expected SWAP_DRAFTER <path> (a DFlash2 file; the drafter of Inkling2 cannot be switched off by a swap)"; return false; }
        for (size_t i = 0; i < ps.kv.size(); ++i) {   // HS3-N1: the keys of the line, as the swap of the model in one_main.cpp checks them: kind=dspark is the one key (the drafter of Inkling2); another key or another kind is refused before the drain
            if (ps.kv[i].first != "kind") { err = "unknown key " + ps.kv[i].first; return false; }
            if (ps.kv[i].second != "dspark") { err = "bad_args: kind=" + ps.kv[i].second + " (the drafter of Inkling2 is kind dspark)"; return false; }
        }
        ink_df2::StFile sf;   // the header and the tensor plan of the DFlash2 file, before the drain (the format of the file is the family's)
        ink_df2::Df2Plan pl;
        std::string e;
        if (!ink_df2::st_open(ps.paths[0], sf, e) || !ink_df2::df2_plan(sf, pl, e)) { err = "bad_file: " + e; return false; }
        sd_path_ = ps.paths[0];
        sd_id_ = ps.id;
        return true;
    }
    bool run_drafter(double drain_ms, std::string& text) {
        std::string fid, serr;
        const bool ok = st_.be->swap_drafter(sd_path_, sd_id_, drain_ms, 0.0, fid, serr);   // the backend takes the tag of the caller where it took the digest (it keeps the first 16 characters as the id)
        text = ok ? "drafter " + fid : serr;
        return ok;
    }
    // The open of the family after a close (Wrap::do_open): the old model file closes, the file that open_reader got opens. The one main closes the family, reads the rows of the new file (probe_file),
    // opens the reader (open_reader) and then the family; a rollback runs the same way with the old path.
    bool reopen(std::string& err) {
        if (next_path_.empty()) { err = "the seam has no model file to open (open_reader gave no path)"; return false; }
        st_.model_close();
        return st_.model_open(next_path_, err);
    }

    // ---- the build symbols (see the macro below) ----
    // The inert handle of strata_one_open_reader. The core reader opens safetensors only (one_reader.hpp: strata_rd_open_safetensors); the Inkling2 file is a .strata, a .gguf or a folder, opened by
    // InkModelFile before the one main starts, and the wrap reads no byte through the handle (ink_one_port.h t_open). So the handle names the container, holds 0 tensors and closes nothing.
    static int open_reader(const std::vector<std::string>& shards, strata_reader* out, std::string* why) {
        if (shards.empty()) { if (why != nullptr) *why = "no model file"; return -1; }
        if (shards.size() != 1) { if (why != nullptr) *why = ink_one_port::one_path_rule(); return -1; }   // HS3-S2: one path (see one_path_rule)
        if (active() != nullptr) active()->next_path_ = shards[0];   // HS-3: the file of this open; the family opens it again after a close (reopen)
        std::memset(out, 0, sizeof(*out));
        out->container = strata_rd_container_of(shards[0].c_str());
        out->count = [](const strata_reader*) -> int { return 0; };
        // RULING-ISEAM-HOLES 2.2 item 2: the 4 reading calls are SET. A later core read through the inert handle gives an error and no crash: meta, at and find return NULL; read returns -1.
        out->meta = [](const strata_reader*, const char*) -> const char* { return nullptr; };
        out->at = [](const strata_reader*, int) -> const strata_rd_tensor* { return nullptr; };
        out->find = [](const strata_reader*, const char*) -> const strata_rd_tensor* { return nullptr; };
        out->read = [](const strata_reader*, const strata_rd_tensor*, uint64_t, void*, uint64_t) -> int { return -1; };
        out->close = [](strata_reader*) {};
        return 0;
    }
    // What the card has now. v_clean_b and free_b are the free video memory (the same form as the other families: the row-based reserve of the core takes the rest off). The pool room has no use
    // for Inkling2 (no experts call, no paged KV): it gets the same number. false: the backend gives no value.
    bool dev_read(one_admit::AdmitIn* in, int64_t* pool_room_b, std::string* why) const {
        const int64_t MiB = 1048576;
        double fm = 0.0, tm = 0.0;
        int64_t free_b = -1;
        if (st_.be->vram_free_mib(&fm, &tm) && tm > 0.0) free_b = static_cast<int64_t>(fm * static_cast<double>(MiB));
        else {
            const ink2::BackendStats bs = st_.be->stats();
            if (bs.vram_total_bytes > 0 && bs.vram_total_bytes >= bs.vram_used_bytes) free_b = static_cast<int64_t>(bs.vram_total_bytes - bs.vram_used_bytes);
        }
        if (free_b < 0) { if (why != nullptr) *why = "the backend gives no free video memory (vram_free_mib and stats)"; return false; }
        in->free_b = free_b;
        in->v_clean_b = free_b;
        // ID3-REH-DIAG (box run q4-g2-id3-1, leg B1: refused with free 71 MiB against the reserve 96 MiB): with v_clean_b = free_b the reserve rule counted the runtime memory (lazy modules, scratch) on top of the
        // reserve and not inside it (reserve_rem_b). The backend keeps the numbers of its live reserve rule: V_clean, the free VRAM and the slabs that the work hook demotes before the step. Else: as above.
        int64_t vc = 0, fb = 0;
        std::vector<int64_t> resident;
        if (st_.be->reserve_budget(&vc, &fb, &resident)) {
            in->v_clean_b = vc;
            in->free_b = fb;
            in->slabs.clear();
            for (const int64_t b : resident) { one_plan::SlabIn x; x.bytes = b; x.state = one_plan::kResident; in->slabs.push_back(x); }
        }
        // U-SCAP (ESC-ID3-HOLES.md H3): AdmitIn::s_cap = the card slots of the backend. The N of the reserve rule (core/one_place.hpp:451) has this cap; with s_cap 0 the admit asked a reserve for N sessions
        // that the backend never keeps on the card, and it could refuse (capacity_refused) where the old loop accepted. The rule of the backend (ink_cuda_backend.cu:195-216), from the facts that the seam holds:
        //   the serial slice (sched_.ser 1 = DPSSER on, MSF off, P > 1: sched_rows_from above): all sessions on ONE card slot (:214) -> 1
        //   MSF active: K = min(P, msf_k()) resident card slots (:199-200)
        //   else P (INK_DPSSER unset, or P 1).
        const int P = std::max(1, st_.opts.parallel);
        in->s_cap = sched_.ser == 1 ? 1 : (st_.be->msf_active() ? std::min(P, ink_trace::msf_k()) : P);
        if (pool_room_b != nullptr) *pool_room_b = free_b;
        return true;
    }

    static Seam*& active_slot() { static Seam* p = nullptr; return p; }
    static Seam* active() { return active_slot(); }
    static strata_family*& modes_slot() { static strata_family* f = nullptr; return f; }

private:
    Start st_;
    ink_one_port::Cfg cfg_;
    strata_one_facts rows_ = {};
    strata_one_facts boot_facts_ = {};
    bool have_rows_ = false;
    SchedRows sched_;
    std::unique_ptr<ink_one_port::Wrap> wrap_;
    std::string sd_path_, sd_id_;   // the drafter swap that waits (begin_drafter checked it)
    std::string next_path_;         // the model file of the last open_reader call
    struct BeDsTapPtrs { int n = 0; const float* p[1] = {nullptr}; };
    struct BeDsAdapter {
        static constexpr unsigned kGateGuards = ink_one_gate::kAll;
        ink2::InkBackend* be = nullptr;
        int last_slot = 0;
        bool ready() const { return be != nullptr && be->dspark_ready(); }
        bool gate(int slot, int64_t anchor_pos) {
            if (be == nullptr || !be->dspark_ready() || anchor_pos <= 0 || anchor_pos > INT32_MAX) return false;
            last_slot = slot;
            return true;
        }
        void draft8(int32_t anchor_tok, int64_t anchor_pos, int32_t* ids7, float* conf7) {
            for (int i = 0; i < 7; ++i) { ids7[i] = 0; conf7[i] = -1.0f; }
            if (be == nullptr || last_slot < 0 || anchor_pos <= 0 || anchor_pos > INT32_MAX) return;
            std::string err;
            const int nd = be->dspark_draft(last_slot, anchor_tok, static_cast<int>(anchor_pos), 7, ids7, err);
            if (nd <= 0) return;
            for (int i = 0; i < nd && i < 7; ++i) conf7[i] = 1.0f;
        }
        void ingest(int, const BeDsTapPtrs&, int, int) {}
        void reset_slot(int slot) { if (last_slot == slot) last_slot = -1; }
    };
    BeDsAdapter ds_adapter_;
    std::unique_ptr<ink_one_dr::DSpark<BeDsAdapter, BeDsTapPtrs>> dspark_;
};

}  // namespace ink_one_seam

// The 3 symbols of the build of the family (one_main.cpp:49-51). Define the macro in ONE translation unit (ink_main.cpp).
#ifdef INK_ONE_SEAM_SYMBOLS
strata_family* strata_one_family(void) { return ink_one_seam::Seam::active() != nullptr ? ink_one_seam::Seam::active()->family() : ink_one_seam::Seam::modes_slot(); }
int strata_one_open_reader(const std::vector<std::string>& shards, strata_reader* out, std::string* why) { return ink_one_seam::Seam::open_reader(shards, out, why); }
bool strata_one_dev_read(one_admit::AdmitIn* in, int64_t* pool_room_b, std::string* why) {
    if (ink_one_seam::Seam::active() == nullptr) { if (why != nullptr) *why = "no seam"; return false; }
    return ink_one_seam::Seam::active()->dev_read(in, pool_room_b, why);
}
#endif
