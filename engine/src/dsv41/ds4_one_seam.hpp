// ds4_one_seam.hpp - E5 unit D-LOOP (14 Dec 2026; plan "The order of consolidation" row 11): the SEAM between the DeepSeek main (ds4_main.cpp) and the
// ONE main (src/one/one_main.cpp). ASD-STE100. Host header, C++17, no CUDA type. Only a build with -DDS4_ONE_BIN=L compiles it (CMakeLists.txt).
// Form: inkling2/ink_one_seam.h. Design: desk/qwen4/plan/e1/ONE-PAGE-CORE-DESIGN.md section 1 (the port) and section 6 row D-LOOP.
//
// It holds no loop, slot table, sampler, parser, scheduler, KV pool, loader, admit rule, keep rule or draft-length rule. It fills the Cfg of the family
// (ds4_family.hpp), sets the optional port calls that need the acts of ds4_main.cpp, writes the model facts file and calls the one main.
// The acts come from ds4_main.cpp as functions:
//   round      one decode round of one conversation (round() of ds4_main.cpp: DSpark, DFlash2 or context drafts, else a plain step)
//   req_start  a request starts (the state of the context drafts); req_end: it ends (the draft report, the expert profile, the strict line)
//   keep       the draft-length rule of DSpark for the drafts of several conversations (dspark_keep_count of ds4_experts_rule.hpp)
//   dev_free   the free video memory now
//
// The port calls of this file:
//   fused_step  one round for the greedy request with no penalty that runs alone. The model keeps its rows in the round (verify or step), so the core
//               must never cut a window: a draft is never an end token (round()), and accepts refuses the loop test (pair.serve.anti_loop).
//   work        m.begin_request() when no other request runs; req_start; at the end the strict line of the hub and req_end
//   serve_bind  the bind hook of the drafter (the read-first pick, pair.sched.keep) and the DSpark drafter behind the drafter port, only where
//               the model drafts for several conversations (2 or more conversations and a loaded DSpark drafter)
// The 3 symbols of the build (one_main.cpp:49-51; DS4_ONE_SEAM_SYMBOLS in ONE translation unit defines them):
//   strata_one_family       the family port of the active seam
//   strata_one_open_reader  an inert handle (strata_rd_open_none): the model read its pack before the one main starts
//   strata_one_dev_read     the free video memory
#pragma once

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <memory>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "../one/core/one_admit.hpp"         // one_admit::AdmitIn
#include "../one/core/one_huge.hpp"          // one_pin_total (the boot baseline: Boot)
#include "ds4_reader_none.hpp"   // strata_rd_open_none (one_reader.hpp stays as the other families read it)
#include "../one/core/one_serve_draft.hpp"   // sv::Draft (serve_bind)
#include "../one/core/one_serve_keep.hpp"    // sv::Keep (serve_bind ParkPort)
#include "../one/opt/one_settle.hpp"         // settle::hook_set (idle expert settle)
#include "ds4_family.hpp"
#include "ds4_one_hub.hpp"                   // strict_at_request_end; the hub includes ds4_one_dr.hpp (df2_close)
#include "ds4_one_pool.hpp"                  // restart (the state of the pool start call goes back at a swap)

// The ONE main (src/one/one_main.cpp:293). The build links it (CMakeLists.txt, DS4_ONE_BIN=L).
int strata_one_main(int argc, char** argv);

namespace ds4_one_seam {

namespace sv = strata::one::serve;

typedef std::function<bool(int slot, int tok, int room, std::vector<int>& out, int& offered, std::string& err)> Round;
typedef std::function<bool(int64_t* free_b, std::string* why)> DevFree;

// HS-4 (finding HS4-B1): the card state BEFORE the first load. ds4_main.cpp loads the model before strata_one_main, so the one main would read the free card memory and the pin ledger AFTER the load
// (one_main.cpp, the boot baseline of the STATE swap rows: vram_free_boot_mib, pin_start_b). The two reads here are the two reads of the one main (its free card memory in MiB through the same dev_free
// call, and one_pin_total). Seam::Seam gives them to the family port (boot_set, boot_free_mib, boot_pin_b; core/one_family.hpp), and the one main takes them from there.
struct Boot {
    bool set = false;          // false: no value (the read failed, or the model was loaded in another way): the core reads the card when it starts
    long long free_mib = 0;    // the free video memory before the load
    long long pin_b = 0;       // the pin ledger before the load
};
inline Boot boot_read(const DevFree& dev_free) {
    Boot b;
    int64_t free_b = -1;
    std::string why;
    if (!dev_free || !dev_free(&free_b, &why)) return b;
    b.set = true;
    b.free_mib = static_cast<long long>(free_b / 1048576);
    b.pin_b = static_cast<long long>(one_pin_total());
    return b;
}
// The load of the start: the card state first (boot_read), then Model::load. The caller of serve_one_loop gives the result to the Start.
inline bool load_booting(strata::ds4::Model& m, const strata::ds4::Options& o, std::string& err, const DevFree& dev_free, Boot* boot) {
    if (boot != nullptr) *boot = boot_read(dev_free);
    return m.load(o, err);
}

struct Start {
    strata::ds4::Model* model = nullptr;   // loaded by the caller
    Round round;                           // the decode round: the conversation is bound; out gets at most `room` tokens, the last one not fed
    std::function<void(int slot)> req_start, req_end;
    std::function<void(const std::string&)> model_error;   // a GPU fault ends the process, as the old loop does
    ds4_family::Drafter::Keep keep;
    std::function<const char*()> context_kind;   // live single-slot implementation, or null
    bool spec = true;                      // --dspark off: no draft of any kind
    std::string pack;                      // --pack; its ds4.txt is the facts of the model
    std::string facts_base;                // STRATA_ONE_MODEL: the model facts data file of the package
    std::vector<int> eos;                  // the end tokens of the start: --eos when eos_given, else those of <pack>/ds4.txt (or the default of the main)
    bool eos_given = false;                // --eos was on the command line: its ids replace the stop rows of the facts files (hot swap F2-AMEND: else the rows of the files stand)
    strata::ds4::Options opts;             // the options of the load: a hot swap loads the next pack with them (Options::pack and the profile beside it change)
    std::function<void(const std::string& pack, const std::vector<int>& stops)> on_swap_open;   // a swap loaded a model: refresh what depends on the pack (the stop ids of the context drafts)
    int max_slots = 1;                     // --parallel
    long long max_ctx = 0;                 // the context of the loaded model
    std::vector<std::string> made_env;     // names that the hub or the load put into the OS environment: no user row for the resolve of the one main (B-4)
    DevFree dev_free;
    Boot boot;                            // HS4-B1: the card state from before the load (load_booting); not set = the one main reads the card when it starts
    std::function<void()> post_close_reset;
    sv::ParkPort park_port;               // DeepSeek full-state ParkPort (ds4_family::make_park_port); bound into Keep::park in cb_serve_bind
    std::FILE* log = stderr;
};

// The model facts file that the one main reads: the data file of the package (STRATA_ONE_MODEL), then <pack>/ds4.txt (a later row of the same name
// wins, strata_oc_set), then the end tokens of --eos (eos_token_id and, for a second one, eot_token_id: the core takes 2). With --eos the end-token rows of the
// 2 files are left out, so the stop tokens of the core are exactly the tokens of --eos. With no --eos (eos empty) the rows of the 2 files stand (HS-4, F2-AMEND).
inline bool write_facts(const std::string& base, const std::string& pack, const std::vector<int>& eos, const std::string& out, std::string* why) {
    if (eos.size() > 2) {
        *why = "--eos names " + std::to_string(eos.size()) + " tokens: the one loop takes 1 or 2 end tokens";
        return false;
    }
    std::ofstream o(out, std::ios::binary | std::ios::trunc);
    if (!o) { *why = "the facts file cannot be written: " + out; return false; }
    const std::string files[2] = {base, pack + "/ds4.txt"};
    bool named = false;
    for (int i = 0; i < 2; ++i) {
        std::ifstream in(files[i], std::ios::binary);
        if (!in) {
            if (i == 1) continue;   // a pack with no ds4.txt: the data file is the facts
            *why = "the model facts file cannot be read (STRATA_ONE_MODEL): " + files[i];
            return false;
        }
        std::string line;
        while (std::getline(in, line)) {
            std::istringstream ls(line);
            std::string k;
            ls >> k;
            if (k.rfind("m.", 0) == 0) k = k.substr(2);
            if (!eos.empty() && (k == "eos_token_id" || k == "eot_token_id")) continue;
            if (k == "model.name") named = true;
            o << line << "\n";
        }
    }
    if (!named) o << "model.name " << ds4_family::pack_leaf(pack) << "\n";   // HS-4: the identity of the park layer (a pack folder has no file_ident); probe_file gives the same row at a swap
    if (!eos.empty()) o << "eos_token_id " << eos[0] << "\n";
    if (eos.size() > 1) o << "eot_token_id " << eos[1] << "\n";
    o.flush();
    if (!o) { *why = "the facts file cannot be written: " + out; return false; }
    return true;
}

class Seam {
public:
    explicit Seam(const Start& s) : st_(s), fam_(cfg_of(s)), rounds_(s.model != nullptr ? static_cast<size_t>(std::max(1, s.model->seq_count())) : 1u, 0) {
        strata_family* f = fam_.port();
        if (s.boot.set) {   // HS4-B1: the boot baseline of the swap rows is the card state from before the load
            f->boot_set = 1;
            f->boot_free_mib = s.boot.free_mib;
            f->boot_pin_b = s.boot.pin_b;
        }
        accepts_ = f->accepts;
        f->accepts = &Seam::cb_accepts;
        close_ = f->close;
        f->close = &Seam::cb_close;
        if (st_.round) f->fused_step = &Seam::cb_fused_step;
        f->work = &Seam::cb_work;
        f->serve_bind = &Seam::cb_serve_bind;
        active_slot() = this;
        if (st_.model != nullptr) {
            strata::ds4::Model* m = st_.model;
            strata::one::settle::hook_set([m](const std::atomic<bool>& cancel) { m->settle_idle(cancel); });
        }
    }
    ~Seam() {
        if (active_slot() == this) {
            strata::one::settle::hook_set(nullptr);
            active_slot() = nullptr;
        }
    }
    Seam(const Seam&) = delete;
    Seam& operator=(const Seam&) = delete;

    strata_family* family() { return fam_.port(); }
    bool dspark_live() const { return dspark_ != nullptr; }   // hot swap: false after a bind for a model with no DSpark drafter

    // The arguments of strata_one_main (one_main.cpp parse_args). --max-slots and --max-context are --parallel and the context of the loaded model.
    std::vector<std::string> main_args(const std::string& facts_file, const std::vector<std::string>& extra) const {
        std::vector<std::string> a = {"strata-one", "--model", st_.pack, "--model-facts", facts_file,
                                      "--max-slots", std::to_string(std::max(1, st_.max_slots)), "--max-context", std::to_string(st_.max_ctx)};
        a.insert(a.end(), extra.begin(), extra.end());
        return a;
    }

    // Write the facts file, print the INFO lines of the model (as serve() does at its start), call the ONE main. The result is its exit code.
    int run_main(const std::vector<std::string>& extra, std::string* why) {
        std::error_code ec;
        const std::filesystem::path tmp = std::filesystem::temp_directory_path(ec);
        const std::string facts = (tmp / ("strata-ds4-one-" + std::to_string(static_cast<long long>(std::chrono::steady_clock::now().time_since_epoch().count())) + ".facts")).string();
        if (!write_facts(st_.facts_base, st_.pack, st_.eos_given ? st_.eos : std::vector<int>(), facts, why)) return 2;
        for (const std::string& l : st_.model->info_lines()) std::printf("%s\n", l.c_str());
        std::fflush(stdout);
        std::vector<std::string> a = main_args(facts, extra);
        std::vector<char*> av;
        for (std::string& x : a) av.push_back(&x[0]);
        av.push_back(nullptr);
        hide_env();
        const int rc = strata_one_main(static_cast<int>(a.size()), av.data());
        restore_env();   // a return before the accepts call
        restore_park_disk_env();
        std::filesystem::remove(facts, ec);
        return rc;
    }

    // B-4: the one main resolves the data files (one_main.cpp step 2), and a name in the OS environment is a user row there. The names of st_.made_env are
    // not of the user: they leave the environment for that resolve. The accepts call is the first port call after it: there they come back, for the DeepSeek
    // code (it reads getenv). Not the 2 names that the core reads as user rows at run time (strata_one_env_os: one_place.hpp:473, one_drafter.hpp:776).
    void hide_env() {
        for (const std::string& n : st_.made_env) {
            const char* v = std::getenv(n.c_str());
            if (v == nullptr) continue;
            hidden_.emplace_back(n, v);
#if defined(_WIN32)
            _putenv_s(n.c_str(), "");
#else
            unsetenv(n.c_str());
#endif
        }
        // Keep STRATA_ONE_PFX_DISK out of one_main.cpp:925's family_park_port (8-byte tag identity would drop real DeepSeek files);
        // bind_keep() opens the disk folder with the real DeepSeek ParkPort identity in cb_serve_bind.
        if (st_.park_port.can_park) {
            const char* pd = strata_one_env_os("STRATA_ONE_PFX_DISK");
            if (pd != nullptr && pd[0] != '\0') {
                park_disk_env_ = pd;
#if defined(_WIN32)
                _putenv_s("STRATA_ONE_PFX_DISK", "");
#else
                unsetenv("STRATA_ONE_PFX_DISK");
#endif
            }
        }
    }
    void restore_env() {
        for (const auto& kv : hidden_) {
            if (kv.first == "STRATA_ONE_RESERVE_MIB" || kv.first == "STRATA_ONE_DRAFT_NODES") continue;
#if defined(_WIN32)
            _putenv_s(kv.first.c_str(), kv.second.c_str());
#else
            setenv(kv.first.c_str(), kv.second.c_str(), 1);
#endif
        }
        hidden_.clear();
    }
    void restore_park_disk_env() {
        if (!park_disk_env_.empty()) {
#if defined(_WIN32)
            _putenv_s("STRATA_ONE_PFX_DISK", park_disk_env_.c_str());
#else
            setenv("STRATA_ONE_PFX_DISK", park_disk_env_.c_str(), 1);
#endif
            park_disk_env_.clear();
        }
    }

    static bool drafter_has(const char* list, const char* kind) {
        if (list == nullptr || *list == '\0') return false;
        const std::string target(kind);
        const std::string s(list);
        for (size_t i = 0; i < s.size();) {
            const size_t j = s.find(',', i);
            const size_t len = (j == std::string::npos) ? (s.size() - i) : (j - i);
            if (len == target.size() && s.compare(i, len, target) == 0) return true;
            if (j == std::string::npos) break;
            i = j + 1;
        }
        return false;
    }

    // serve_bind: keep and draft are the objects of one_main.cpp (draft.on and draft.cfg are set when a drafter is on)
    void bind_keep(sv::Keep& keep) {
        if (!st_.park_port.can_park) return;
        const char* sk = std::getenv("STRATA_DS4_SLOT_KEEP");
        const bool disabled = (sk != nullptr && std::atoi(sk) == 0);
        sv::ParkConfig pcfg;
        if (!disabled) {
            const strata_oc_facts* pf = strata_one_params_facts();
            double cap_mib = 0.0, ram_mib = 0.0, min_tok = 0.0, over_keep = 0.0;
            if (pf != nullptr) {
                (void) strata_oc_get_dbl(pf, "pair.park.cap_mib", &cap_mib);
                (void) strata_oc_get_dbl(pf, "pair.park.ram_mib", &ram_mib);
                (void) strata_oc_get_dbl(pf, "pair.park.min_tokens", &min_tok);
                (void) strata_oc_get_dbl(pf, "pair.park.oversize_keep", &over_keep);
            }
            pcfg.cap_default = static_cast<int64_t>(cap_mib * 1048576.0);
            if (const char* gb = std::getenv("STRATA_DS4_SLOT_GB"); gb != nullptr && std::atof(gb) > 0.0)
                pcfg.cap_bytes = static_cast<int64_t>(std::atof(gb) * 1073741824.0);
            pcfg.ram_bytes = static_cast<int64_t>(ram_mib * 1048576.0);
            pcfg.min_tokens = std::max(1, static_cast<int>(min_tok));
            pcfg.set_oversize_keep_row(over_keep);
            std::string dir = (park_disk_env_ != "0") ? park_disk_env_ : std::string();
            if (dir.empty()) {
                const char* sd = std::getenv("STRATA_DS4_SLOT_DIR");
                if (sd != nullptr && sd[0] != '\0') dir = sd;
            }
            pcfg.dir = dir;
            pcfg.identity = []() { return std::string("ds4;"); };
        }
        (void) keep.park.start(st_.park_port, pcfg, nullptr, st_.log);
    }

    void bind(sv::Draft& draft) {
        dspark_.reset();   // HS-4: a swap binds again; the drafter of the model that left must not stay when the new model has none (keep is not touched here: keep.swap.* stands)
        strata::ds4::Model* m = st_.model;
        // step_multi_spec needs the model's verify backups. The single-slot
        // round can serve a context draft instead, but never over a live DSpark.
        if (m->draft_block() == 0 && m->seq_count() > 1) draft.on = false;
        draft.cfg.fused_handles_room1 = (st_.round != nullptr);   // G4A-E1: cb_fused_step handles budget->max_depth == 0 (room == 1) and logs/observes plain steps
        draft.hooks.bind = [m](int slot) { m->seq_bind(slot); };
        draft.hooks.ready = [m](int, int64_t) { return m->seq_count() > 1 && m->draft_block() > 0; };
        const char* dr = strata_dr_env_drafter();
        const bool want_ds = drafter_has(dr, "dspark");
        draft.fused_kind.clear();
        if (st_.round && st_.spec) {
            if (m->draft_block() > 0) {
                if (want_ds) draft.fused_kind = "dspark";
            } else if (st_.context_kind) {
                const char* kind = st_.context_kind();
                if (kind && drafter_has(dr, kind)) draft.fused_kind = kind;
            }
        }
        if (draft.on && want_ds && st_.spec && st_.keep && m->seq_count() > 1 && m->draft_block() > 0) {
            dspark_.reset(new ds4_family::Drafter(m, st_.keep, st_.log));
            draft.add(dspark_->port(), dspark_->batch(), "dspark");
        }
    }

    bool dev_read(one_admit::AdmitIn* in, int64_t* pool_room_b, std::string* why) const {
        int64_t free_b = -1;
        if (!st_.dev_free || !st_.dev_free(&free_b, why)) return false;
        in->free_b = free_b;
        in->v_clean_b = free_b;
        if (pool_room_b != nullptr) *pool_room_b = free_b;
        return true;
    }

    static Seam*& active_slot() {
        static Seam* p = nullptr;
        return p;
    }
    static strata_family*& modes_slot() {
        static strata_family* f = nullptr;
        return f;
    }

private:
    static ds4_family::Cfg cfg_of(const Start& s) {
        ds4_family::Cfg c;
        c.model = s.model;
        c.loaded = true;   // the caller loaded the model: the core calls spec before open
        c.log = s.log;
        c.model_error = s.model_error;
        c.opts = s.opts;   // a swap loads the next pack with these (Family::set_pack changes the pack and the profile beside it)
        c.stops = s.eos;
        c.on_load = s.on_swap_open;
        c.on_post_close_reset = s.post_close_reset;
        return c;
    }
    // The close of a swap: the family unloads the model; then what the model of the old pack made in the process goes too: the state of the pool start call (the next load decides again)
    // and the DFlash2 port, net and tap source. The next close is the end of the run: the same calls are harmless there.
    // CLOSE-AFTER-SPEC contract (HS-4 and HS-2 fix 3): spec loads the model of a swap before open runs, so the core calls close for a swap or a boot that fails after spec and before
    // open succeeded (resolve failure, a refused pair=, a failed roll back), and at QUIT. A call on a family with nothing loaded changes nothing: the family close does no model call, and the pool
    // restart and the DFlash2 close are safe to repeat.
    // HS4-S2: the names of the hub that the first run put back (cb_accepts) leave the OS environment again: the resolve of the next swap (one_main.cpp:410) must not read them as user rows.
    static void cb_close(strata_family* f) {
        Seam* s = active_slot();
        if (s == nullptr) return;
        s->close_(f);
        (void) ds4_one_pool::restart(std::max(1, s->st_.max_slots));
        ds4_one_dr::df2_close();
        s->hide_env();
    }
    static int refuse(const std::string& why) {
        Seam* s = active_slot();
        strata_one_fault(s != nullptr ? s->st_.log : stderr, "DS4_SEAM", why.c_str());
        return -1;
    }

    static int cb_accepts(strata_family* f, const strata_one_facts* facts, char* why, size_t nwhy) {
        Seam* s = active_slot();
        if (s == nullptr) return 1;
        s->restore_env();   // B-4: the resolve of the one main is done
        const int rc = s->accepts_(f, facts, why, nwhy);
        if (rc != 0) return rc;
        double v = 0.0;
        if (facts != nullptr && strata_one_get_any(facts, "pair.serve.anti_loop") != nullptr && (!strata_one_fact_dbl(facts, "pair.serve.anti_loop", &v) || v != 0.0)) {
            if (why != nullptr && nwhy > 0) std::snprintf(why, nwhy, "%s", "pair.serve.anti_loop (the DeepSeek round keeps its rows, so the core cannot cut a window: the row must be 0 or absent)");
            return 1;
        }
        return 0;
    }

    static int cb_fused_step(strata_family*, int slot, int32_t anchor_tok, int64_t anchor_pos, const strata_dr_budget* budget, int32_t* emit, int cap,
                             int* n_emit, int* n_drafted) {
        Seam* s = active_slot();
        if (n_emit != nullptr) *n_emit = 0;
        if (n_drafted != nullptr) *n_drafted = 0;
        if (s == nullptr || budget == nullptr || emit == nullptr || n_emit == nullptr || n_drafted == nullptr || cap < 1) return refuse("fused_step: bad arguments");
        strata::ds4::Model& m = *s->st_.model;
        if (slot < 0 || slot >= m.seq_count() || static_cast<size_t>(slot) >= s->rounds_.size()) return refuse("fused_step: slot " + std::to_string(slot) + " is not a conversation");
        if (m.seq_pos(slot) != anchor_pos)
            return refuse("fused_step: position " + std::to_string(static_cast<long long>(anchor_pos)) + ", the conversation is at " + std::to_string(static_cast<long long>(m.seq_pos(slot))));
        const long long room = std::min<long long>({static_cast<long long>(budget->max_depth) + 1, static_cast<long long>(cap), static_cast<long long>(m.max_context()) - anchor_pos});
        if (room < 1) return 0;   // no row ran: the core goes on
        m.seq_bind(slot);
        std::vector<int> out;
        int offered = 0;
        std::string err;
        if (!s->st_.round(slot, anchor_tok, static_cast<int>(room), out, offered, err)) {
            if (s->st_.model_error) s->st_.model_error(err);
            return refuse("fused_step: " + err);
        }
        const int n = static_cast<int>(out.size());
        if (n < 1 || n > room) return refuse("fused_step: the round gave " + std::to_string(n) + " tokens for a room of " + std::to_string(room));
        if (m.seq_pos(slot) != anchor_pos + n)
            return refuse("fused_step: the model kept " + std::to_string(static_cast<long long>(m.seq_pos(slot) - anchor_pos)) + " rows, not " + std::to_string(n));
        if (offered < 0 || offered > budget->max_depth) return refuse("fused_step: " + std::to_string(offered) + " drafts for a depth of " + std::to_string(budget->max_depth));
        // the router's flag (every number NaN), as serve() polls it: at the first round of a request and every 8th
        if ((s->rounds_[static_cast<size_t>(slot)]++ % 8) == 0 && m.router_nonfinite())
            return refuse("fused_step: the model's numbers went non-finite (NaN reached the router)");
        for (int i = 0; i < n; ++i) emit[i] = out[static_cast<size_t>(i)];
        *n_emit = n;
        *n_drafted = offered;
        return 0;
    }

    static void cb_work(strata_family*, int slot, int on, int) {
        Seam* s = active_slot();
        if (s == nullptr) return;
        if (on != 0) {
            s->st_.model->seq_bind(slot);
            if (s->n_work_++ == 0) s->st_.model->begin_request();   // between requests only (DISK_SKIP_AUTO)
            if (slot >= 0 && static_cast<size_t>(slot) < s->rounds_.size()) s->rounds_[static_cast<size_t>(slot)] = 0;
            if (s->st_.req_start) s->st_.req_start(slot);
        } else {
            if (s->n_work_ > 0) --s->n_work_;
            ds4_one_hub::strict_at_request_end();   // STRATA_ONE_STRICT=1: the STATE line at the request end, as serve(); else nothing
            if (s->st_.req_end) s->st_.req_end(slot);
        }
    }

    static int cb_serve_bind(strata_family* f, void* keep, void* draft, char* why, size_t nwhy) {
        Seam* s = active_slot();
        if (keep == nullptr || draft == nullptr || s == nullptr || s->family() != f) {
            if (why != nullptr && nwhy > 0) std::snprintf(why, nwhy, "%s", "no active DeepSeek seam, or keep or draft is NULL");
            return -1;
        }
        s->bind_keep(*static_cast<sv::Keep*>(keep));
        s->bind(*static_cast<sv::Draft*>(draft));
        return 0;
    }

    Start st_;
    ds4_family::Family fam_;
    std::unique_ptr<ds4_family::Drafter> dspark_;
    int (*accepts_)(strata_family*, const strata_one_facts*, char*, size_t) = nullptr;
    void (*close_)(strata_family*) = nullptr;
    std::vector<unsigned> rounds_;
    std::vector<std::pair<std::string, std::string>> hidden_;   // the names that hide_env() took out, with their values
    std::string park_disk_env_;                                  // STRATA_ONE_PFX_DISK captured before one_main.cpp:925
    int n_work_ = 0;
};

}  // namespace ds4_one_seam

// The 3 symbols of the build of the family (one_main.cpp:49-51). Define the macro in ONE translation unit (ds4_main.cpp).
#ifdef DS4_ONE_SEAM_SYMBOLS
strata_family* strata_one_family(void) { return ds4_one_seam::Seam::active_slot() != nullptr ? ds4_one_seam::Seam::active_slot()->family() : ds4_one_seam::Seam::modes_slot(); }
int strata_one_open_reader(const std::vector<std::string>& shards, strata_reader* out, std::string* why) {
    if (shards.empty() || strata_rd_open_none(shards[0].c_str(), out) != 0) {
        if (why != nullptr) *why = "no model file";
        return -1;
    }
    return 0;   // (HS-4: the pack of a swap is not given here: probe_file gives the row m.pack_dir, and the family loads that pack)
}
bool strata_one_dev_read(one_admit::AdmitIn* in, int64_t* pool_room_b, std::string* why) {
    if (ds4_one_seam::Seam::active_slot() == nullptr) {
        if (why != nullptr) *why = "no seam";
        return false;
    }
    return ds4_one_seam::Seam::active_slot()->dev_read(in, pool_room_b, why);
}
#endif
