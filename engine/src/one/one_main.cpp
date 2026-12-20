// one_main.cpp - the ONE main of the ONE ENGINE (step E2, unit MAIN, 10 Dec 2026). ASD-STE100. C++17. Host code (the card parts are in the build of the family).
// Design: desk/qwen4/plan/e1/ONE-PAGE-CORE-DESIGN.md section 2 (row MAIN) and section 6 (row MAIN). Ruling: desk/qwen4/plan/rulings/ESC-PORT-HOLES.md.
// Source of the start order: Q/main.cpp of commit bb3fd89 (desk/qwen4/plan/e1/C5.md table A). MAIN holds no scheduler, KV pool, graph, reserve, loader, lane,
// drafter port, trace or state path: it CALLS the core parts. It holds no PC constant and no model constant: each number is a DATA ROW read through the core
// resolver (strata_op_resolve and the facts) or a switch read through strata_one_env. A build links ONE family: there is no registry.
//
// The start order (each step that fails is ONE line "[one-fault] ONE_MAIN: <reason>" and exit code 2; the family and the core parts print their own fault line):
//   1. Arguments: --model (one or more shards), --model-facts, --max-slots, --max-context, --check, --help.
//   2. The data files of the core: STRATA_ONE_PROFILE, STRATA_ONE_PC, STRATA_ONE_PAIR and --model-facts through strata_op_resolve.
//   3. The family of the build (strata_one_family) and its start check: strata_fam_check (accepts: the name of the missing row).
//   4. The data rows of MAIN (table kRows): a row that is missing or not a number in its range is a fault with the NAME of the row.
//   5. The state kinds of the family (spec) and the paged KV (kv_pos_bytes for the formats 0 and the KV format): the config of the block table.
//   6. The step limits: the read chunk (the switch STRATA_ONE_READ_CHUNK, else the optional pair row pair.serve.read_chunk, else the row m.reserve.m_forest_cap) and the stop tokens.
//   7. --check stops here: the STATE line and exit 0 (no card, no file).
//   8. The card side: the read of the device (the room), the file (the reader), family.open, the pools (when the family has experts), the block table, the slots.
//   9. The serve loop: Slots, Commands, Step, Draft, Keep and Serve with their hooks, then announce and run.
// The 3 symbols that the build of the family defines (no weak symbol; a build that lacks one does not link):
//   strata_one_family    the family port of the build (the object lives for the whole run)
//   strata_one_open_reader   opens the model file(s) as a strata_reader (a safetensors build forwards to strata_rd_open_safetensors of the core)
//   strata_one_dev_read  what the card and the RAM have now (AdmitIn) and the pool room in bytes (the old qwen4_read_device)
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#include <sys/stat.h>
#ifdef _WIN32
#include <windows.h>
#else
#include <dlfcn.h>
#endif

#include "core/one_core.hpp"
#include "core/one_calib.hpp"
#include "core/one_params.hpp"
#include "core/one_state.hpp"
#include "core/one_facts.hpp"
#include "core/one_family.hpp"
#include "core/one_huge.hpp"
#include "core/one_lane.hpp"
#include "core/one_lookup.hpp"
#include "core/one_kv.hpp"
#include "core/one_place.hpp"
#include "core/one_admit.hpp"
#include "core/one_mover.hpp"
#include "core/one_store.hpp"   // mem_available_bytes (the live free RAM of the park sizing)
#include "core/one_session_mem.hpp"
#include "core/one_serve.hpp"
#include "core/one_serve_draft.hpp"
#include "core/one_serve_keep.hpp"
#include "core/one_vram_guard.hpp"
#include "opt/one_chain.hpp"
#include "trace/one_trace_lane.hpp"
#include "strata/core/volta_forever.hpp"

// ---- the symbols of the build of the family -------------------------------------------------------------------------------------------------------------
strata_family* strata_one_family(void);
int strata_one_open_reader(const std::vector<std::string>& shards, strata_reader* out, std::string* why);
bool strata_one_dev_read(one_admit::AdmitIn* in, int64_t* pool_room_b, std::string* why);

namespace {

namespace sv = strata::one::serve;
using strata::one::SessionMem;

// HOT SWAP (unit HS-2): at the start a fault ends the program (exit 2). In a model swap the same fault is an exception that run_model catches: the swap rolls back and the answer is SWAPERR.
struct SwapFail { std::string why; };
bool g_swapping = false;

// HOT SWAP (unit HS-2 fix 3), the contract of the close after spec: a family may load its model in spec, before open runs (DeepSeek: ds4 ensure_loaded in cb_spec). g_loaded is that family from the call of spec until the call of its close.
// The core calls close for it when the start or a swap fails after spec and before open worked (the faults below, the roll back that fails), and at the end of the run. The family close is idempotent: a second call, or a call on a family that
// loaded nothing, does nothing (the core clears g_loaded first, so it calls close ONE time for each spec).
strata_family* g_loaded = nullptr;
void close_loaded() {
    strata_family* f = g_loaded;
    g_loaded = nullptr;
    if (f != nullptr) f->close(f);
}

// U-CORE-HOOKS: the card query of the VRAM guard (core/one_vram_guard.hpp) is the card read of the family (strata_one_dev_read). The guard starts in the core for each family and the core makes
// no CUDA call. The policy reads the headroom (the free card memory) only. The card total is the PC row pc.gpu.vram_mib; with no row it is the free value (never 0: the guard needs a total).
bool vg_card_mem(void*, size_t* free_b, size_t* total_b) {
    one_admit::AdmitIn in;
    int64_t room = 0;
    std::string why;
    if (!strata_one_dev_read(&in, &room, &why) || in.free_b < 0) return false;
    const double vram_mib = one_row("pc.gpu.vram_mib");
    *free_b = (size_t) in.free_b;
    *total_b = std::max<size_t>(std::max<size_t>((size_t) in.free_b, vram_mib > 0 ? ((size_t) vram_mib << 20) : 0), 1);
    return true;
}

// The swap hooks of the model (keep.swap.begin_model, run_model) are named call objects: wire_model sees by the type whether the bind call of a family replaced them (it then sets them again, and it never replaces them while a swap runs in them).
template <class F> struct Own { F* f; template <class... A> bool operator()(A&&... a) const { return (*f)(std::forward<A>(a)...); } };

// The group swap of STATE is one record for each model swap, and the record of the exit holds none: the entries of the group go at once after its line (the kit counts N records for N swaps).
// The core has no call for it, and a new call in core/one_state.hpp changes the text of the old Inkling binary (e3/I-LOOP.sh part 1 and e3/I-BIN.sh fail): the call stays here, with the owner of the group.
void state_drop(const char* group) {
    strata_one_st_t* s = strata_one_st();
    int j = 0;
    for (int i = 0; i < s->n; ++i)
        if (std::strcmp(s->e[i].g, group) != 0) { if (j != i) s->e[j] = s->e[i]; ++j; }
    s->n = j;
}

// A part of the core already printed its own fault line (the family check, the chain): the start ends with exit 2, a swap rolls back. The one exit of the start: the family that loaded in spec closes first (see g_loaded).
[[noreturn]] void bail(const std::string& why) {
    if (g_swapping) throw SwapFail{why};
    std::fflush(stderr);
    close_loaded();
    strata_one_fatal_exit(2);
    std::abort();   // not reached
}

[[noreturn]] void fault(const std::string& why) {
    if (!g_swapping) strata_one_fault(stderr, "ONE_MAIN", why.c_str());
    bail(why);
}

struct Args {
    std::vector<std::string> shards;
    std::string model_facts;
    int max_slots = 0;    // 0: the row pair.max_slots
    int max_ctx = 0;      // 0: the row pair.serve.max_ctx
    bool check = false;
    bool help = false;
    bool serve = false;   // --serve: the front starts the program with it; the program always serves, so the flag does nothing
};

void usage(FILE* f) {
    std::fprintf(f,
                 "usage: strata-one --model SHARD [--model SHARD ...] --model-facts FILE [--max-slots N] [--max-context N] [--serve] [--check]\n"
                 "  the data files of the one core come from STRATA_ONE_PROFILE, STRATA_ONE_PC and STRATA_ONE_PAIR\n"
                 "  the requests come on the standard input in the dialect of `strata --serve` (GEN, BGEN, BCO, STOP, BSTOP, BYIELD, QUIT)\n"
                 "  --check   resolve the data, start-check the family, check the rows, print the STATE line, exit 0 (no card, no model file)\n");
}

bool parse_int(const char* s, long lo, long hi, int* out) {
    char* end = nullptr;
    const long v = std::strtol(s, &end, 10);
    if (end == s || *end != '\0' || v < lo || v > hi) return false;
    *out = (int) v;
    return true;
}

bool parse_args(int argc, char** argv, Args* a, std::string* why) {
    for (int i = 1; i < argc; ++i) {
        const std::string k = argv[i];
        auto val = [&](std::string* out) -> bool {
            if (i + 1 >= argc) { *why = k + " needs a value"; return false; }
            *out = argv[++i];
            return true;
        };
        std::string v;
        if (k == "--help" || k == "-h") a->help = true;
        else if (k == "--check") a->check = true;
        else if (k == "--serve") a->serve = true;
        else if (k == "--model") { if (!val(&v)) return false; a->shards.push_back(v); }
        else if (k == "--model-facts") { if (!val(&a->model_facts)) return false; }
        else if (k == "--max-slots") { if (!val(&v)) return false; if (!parse_int(v.c_str(), 1, 1 << 20, &a->max_slots)) { *why = "--max-slots is not a whole number 1 .. 1048576"; return false; } }
        else if (k == "--max-context") { if (!val(&v)) return false; if (!parse_int(v.c_str(), 2, 1 << 30, &a->max_ctx)) { *why = "--max-context is not a whole number 2 .. 1073741824"; return false; } }
        else { *why = "unknown argument " + k; return false; }
    }
    return true;
}

// ---- the data rows of MAIN ------------------------------------------------------------------------------------------------------------------------------
// One row: its key, the range of its value, and if the row must be there. An optional row that is not there reads 0 (the meaning "off" or "not set" of the part that reads it).
struct RowSpec { const char* key; double lo, hi; bool required; };
enum {
    R_VOCAB, R_VOCAB_UNP, R_HIDDEN, R_EOS, R_EOT, R_M_CAP, R_READ_CHUNK, R_READ_SLOT_ROWS, R_SLOTS, R_MAX_CTX, R_SEED, R_ADMIT_MIN, R_ANTI_LOOP, R_CARD_TOK,
    R_ALIGN, R_KV_MIN_CTX, R_OWNER_RAM, R_PC_RAM,
    R_CKPT_MIN, R_CKPT_SLOTS, R_CKPT_END_SKIP, R_PFX_STEP, R_PFX_RUNGS, R_PFX_TAIL, R_PFX_FLOOR, R_PFX_PIN_MIN, R_PFX_KEEP_MAX, R_PFX_BUDGET_MIB, R_MAX_DEFER, R_PARK_CAP, R_PARK_RAM, R_PARK_MIN, R_PARK_OVERSIZE, R_PARK_AUTO_PCT, R_PARK_AUTO_CAP, R_PARK_AUTO_MIN, R_PARK_AUTO_STEP, R_PARK_PIN_STAGE,
    R_POOL_MIN_MIB, R_POOL_INIT_MIB, R_KV_RANGE_MIB, R_POOL_SLOTS_MAX, R_POOL_IDLE_KEEP_MIB,
    R_SCHED_SER, R_SCHED_SLICE, R_SCHED_KEEP,
    R_N
};
const RowSpec kRows[R_N] = {
    {"m.vocab", 1, 1 << 30, true},                       // StepConfig::vocab when m.vocab_unpadded is not there (the key map also reads m.vocab_size)
    {"m.vocab_unpadded", 1, 1 << 30, false},             // StepConfig::vocab when it is there: the width of ONE logits row (E34-FIX R1). Must not be above m.vocab (a family with a padded vocabulary writes the narrow rows)
    {"m.hidden_size", 1, 1 << 24, true},                 // StepConfig::hidden and Commands::hidden
    {"m.eos_token_id", 0, 1 << 30, true},                // StepConfig::stop_ids (E2-S12-FIX N3: the facts struct has no stop row; the loader of the file writes this one)
    {"m.eot_token_id", 0, 1 << 30, false},               // StepConfig::stop_ids, a second end token when the file has one
    {"m.reserve.m_forest_cap", 1, 1 << 20, true},        // StepConfig::chunk when neither STRATA_ONE_READ_CHUNK nor pair.serve.read_chunk is set (the rows that the cap leaves). It also sizes the logits rows and the drafter rows: it is not the read chunk lever
    {"pair.serve.read_chunk", 1, 1048576, false},        // StepConfig::chunk when STRATA_ONE_READ_CHUNK is not set: the read chunk of this model on this PC (ILOOP-FINDINGS 2.2). Not there = the row m.reserve.m_forest_cap (the parent)
    {"pair.serve.read_slot_rows", 1, 1048576, false},    // StepConfig::read_slot_rows: the most read rows of one slot in one pass (MS-CORE X.2). Not there = 0 (no limit)
    {"pair.max_slots", 1, 1 << 20, false},               // the slot table size (the flag --max-slots wins); one of the two must be given
    {"pair.serve.max_ctx", 2, 1 << 30, false},           // the context of a slot (the flag --max-context wins); one of the two must be given
    {"pair.serve.seed", 1, 9e15, true},                  // Slots: the seed of a request that sends none
    {"pair.serve.admit_min", 0, 1 << 20, false},         // StepConfig::admit_min (0 = the even split)
    {"pair.serve.anti_loop", 0, 1, false},               // StepConfig::anti_loop
    {"pair.serve.card_tok", 0, 1, false},                // StepConfig::card_tok, the card token lever of the core (0 = off; E2-S2-FIX). A data row: the lever is dynamic for each model and PC (Mo O-08)
    {"pair.kv.align_tokens", 1, 65536, false},           // SessionMem::Cfg::align (needed when the family pages its KV)
    {"pair.kv_fmt_min_ctx", 0, 1e12, false},             // SessionMem::Cfg::min_ctx (the threshold of the KV format)
    {"owner.min_avail_ram_gb", 0, 1e6, false},           // AdmitIn::owner_min_ram_b when the card read gives none
    {"pc.mem.avail_gb", 0, 1e6, false},                  // AdmitIn::ram_avail_b when the card read gives none
    {"pair.keep.ckpt_min_prompt", 0, 1 << 30, false},    // KeepConfig (0 = off)
    {"pair.keep.ckpt_slots", 0, 64, false},              // KeepConfig::ckpt_slots (Ruling AL.1 C1; absent or 0 = 1)
    {"pair.keep.ckpt_end_skip", 0, 1, false},            // KeepConfig::ckpt_end_skip (1 = no prompt_len save when the prompt_len - 1 save exists; absent or 0 = old behavior; CFIX rank 5)
    {"pair.keep.pfx_step", 0, 1 << 30, false},
    {"pair.keep.pfx_rungs", 0, 1 << 20, false},
    {"pair.keep.pfx_tail", 0, 1 << 30, false},
    {"pair.keep.pfx_floor", 0, 1 << 30, false},
    {"pair.keep.pfx_pin_min", 0, 1 << 30, false},
    {"pair.keep.pfx_keep_max", 0, 1024, false},
    {"pair.keep.pfx_budget_mib", 0, 1e9, false},
    {"pair.keep.max_defer", 0, 1 << 20, false},
    {"pair.park.cap_mib", 0, 1e9, false},                // ParkConfig::cap_default (0 = the disk layer stays off)
    {"pair.park.ram_mib", -1, 1e9, false},               // ParkConfig::ram_bytes (0 = no RAM park list; -1 = size it from the live free RAM after the model load, the floor is owner.min_avail_ram_gb, and the 4 rows pair.park.auto_*)
    {"pair.park.min_tokens", 0, 1e9, false},             // ParkConfig::min_tokens
    {"pair.park.oversize_keep", 0, 1e6, false},          // ParkConfig::oversize_keep (0 = the store default)
    {"pair.park.auto_pct", 0, 100, false},               // park_auto_ram_mib: the share of the RAM above that floor, in percent
    {"pair.park.auto_cap_mib", 0, 1e9, false},           // park_auto_ram_mib: the most it gives
    {"pair.park.auto_min_mib", 0, 1e9, false},           // park_auto_ram_mib: less than this is off
    {"pair.park.auto_step_mib", 0, 1e9, false},          // park_auto_ram_mib: the size is a multiple of this
    {"pair.park.pin_stage", 0, 1, false},               // P13: only 1 requests pinned KV staging. Missing or 0 keeps pageable copies.
    {"pair.pool.min_mib", 0, 1e9, false},                // the floor of the expert pool (one_pool_start_n); only read when the family has experts
    {"pair.pool.init_mib", 0, 1e9, false},               // the expert pool at the start; only read when the family has experts
    {"pair.kv.range_mib", 0, 1e9, false},                // the address range of the KV pool; read when the family pages its KV or has experts
    {"pair.pool.slots_max", 1, ONE_POOL_SLOTS_HI, false}, // read by one_pool_slots_allowed (admit rule of unit ADMIT)
    {"pair.pool.idle_keep_mib", 0, 1e9, false},          // review rank 17: the card room that the idle promote leaves free for the next admit (on top of the reserve row). Not there = 0 = the old binary (promote to the reserve)
    {"pair.sched.ser", 0, 1, false},                     // U13 SchedPlan::ser: 1 = the serial slice (a step of ONE session; the family gives the bind call). Not there = 0 = the parent loop (RULING-L-DPSSER.md)
    {"pair.sched.ser_slice", 0, 2147483647, false},      // U13 SchedPlan::slice: the steps of a slice, 0 = to the end of the request. Not there = 0
    {"pair.sched.keep", 0, 64, false}                    // ID3 U-MAIN SchedPlan::keep: the most active slots of a pass (the old K of ink_serve.h:1154); 0 or not there = off. The family gives the bind call (RULING-ID3-UNITS.md section 3)
};

struct Rows {
    double v[R_N];
    bool present[R_N];
    double operator[](int i) const { return v[i]; }
    long long n(int i) const { return (long long) v[i]; }
};

// What the idle promote keeps free on the card (review rank 17): the reserve row and the row pair.pool.idle_keep_mib (MiB). A negative or missing value counts 0.
uint64_t idle_keep_bytes(double reserve_b, double idle_keep_mib) {
    return (uint64_t) std::max<double>(0.0, reserve_b) + (uint64_t) (std::max<double>(0.0, idle_keep_mib) * 1048576.0);
}

// Read all rows. The first row that is missing (required) or bad gives a fault with its name. f: the facts as the family port reads them (the key map of the core).
Rows read_rows(const strata_one_facts* f) {
    Rows r;
    for (int i = 0; i < R_N; ++i) {
        r.v[i] = 0.0;
        r.present[i] = false;
        const char* t = strata_one_get_any(f, kRows[i].key);
        if (t == nullptr) {
            if (kRows[i].required) fault(std::string("the row ") + kRows[i].key + " is missing from the data files");
            continue;
        }
        double d = 0.0;
        if (!strata_one_fact_dbl(f, kRows[i].key, &d) || d < kRows[i].lo || d > kRows[i].hi)
            fault(std::string("the row ") + kRows[i].key + " is \"" + t + "\", not a number in " + std::to_string((long long) kRows[i].lo) + " .. " + std::to_string((long long) kRows[i].hi));
        r.v[i] = d;
        r.present[i] = true;
    }
    for (int i = R_SCHED_SER; i <= R_SCHED_KEEP; ++i)   // the 3 rows of the slice and the K cap are whole numbers (0.5 would read as 0 and hide a bad row)
        if (r.present[i] && r.v[i] != (double) (long long) r.v[i])
            fault(std::string("the row ") + kRows[i].key + " is \"" + strata_one_get_any(f, kRows[i].key) + "\", not a whole number");
    return r;
}

// The facts of the resolver (strata_oc_facts) in the form that the family port reads (strata_one_facts): the same keys and values.
void to_one_facts(const strata_oc_facts* from, strata_one_facts* to) {
    std::memset(to, 0, sizeof(*to));
    for (int i = 0; i < from->n; ++i) strata_one_set(to, from->a[i].k, from->a[i].v);
}

// STRATA_ONE_READ_CHUNK: unset or empty = 0 (the rows that the cap leaves); else a whole number 1 .. 1048576. Any other text is a fault (the old read_chunk_from_env of Q/).
int read_chunk_switch() {
    const char* v = strata_one_env("STRATA_ONE_READ_CHUNK");
    if (v == nullptr || v[0] == '\0') return 0;
    int n = 0;
    if (!parse_int(v, 1, 1048576, &n)) fault(std::string("STRATA_ONE_READ_CHUNK=") + v + " is not a whole number 1 .. 1048576");
    return n;
}

// What the loop needs of the pools. The KV pool exists for a family that pages its KV and for a family that gives experts(). The expert pool exists only for a family that gives experts() (mover: give_to_kv and take_from_kv). MAIN sets family.expert_base and copies the start bodies (mover::first_fill) when it makes the expert pool.
struct Pools {
    std::unique_ptr<strata::one::VmmPool> experts, kv;
    strata::one::mover::Mover mv;
    bool has_experts() const { return experts != nullptr; }
    bool on() const { return experts != nullptr && kv != nullptr; }
};

// Host-device KV block copy via CUDA Driver API (libcuda.so.1 / nvcuda.dll) with runtime-API fallback, avoiding link-time card dependencies in host builds.
struct DevKvCopy {
    using DrvDtoHFn = int (*)(void*, uint64_t, size_t);
    using DrvHtoDFn = int (*)(uint64_t, const void*, size_t);
    using RtMemcpyFn = int (*)(void*, const void*, size_t, int);
    using SyncFn = int (*)();
    // Pinned staging (unit Q4HOT, review rank 35 step 1: "fix the copy (async, pinned) first"). The driver copies from the pinned block with the async calls on the null stream.
    // Any missing symbol or a failed alloc leaves the pageable copy below as the path (no new fault).
    using HostAllocFn = int (*)(void**, size_t, unsigned);   // cuMemHostAlloc(pp, bytes, flags)
    using HostFreeFn = int (*)(void*);                         // cuMemFreeHost
    using DrvDtoHAsyncFn = int (*)(void*, uint64_t, size_t, void*);   // cuMemcpyDtoHAsync_v2(host, dev, n, stream)
    using DrvHtoDAsyncFn = int (*)(uint64_t, const void*, size_t, void*);   // cuMemcpyHtoDAsync_v2(dev, host, n, stream)
    using StreamSyncFn = int (*)(void*);                       // cuStreamSynchronize(stream)
    struct Stage {
        HostAllocFn alloc = nullptr;
        HostFreeFn release = nullptr;
        void* p = nullptr;
        std::mutex m;
        bool warned = false;

        void fallback(const char* why) {
            if (!warned) std::fprintf(stderr, "[one-main] park.pin_stage: %s, using pageable KV copy\n", why);
            warned = true;
        }
        // Called under m on the first valid copy in either direction. Try once per model.
        bool ensure(size_t n) {
            if (p != nullptr) return true;
            if (alloc == nullptr) return false;
            const auto allocate = std::exchange(alloc, nullptr);
            if (!one_pin_reserve("park", n)) { fallback("pin cap"); return false; }
            void* block = nullptr;
            if (allocate(&block, n, 0) != 0 || block == nullptr) {
                one_pin_release("park", n);
                fallback("allocation failed");
                return false;
            }
            p = block;
            bytes = n;
            return true;
        }
        size_t bytes = 0;
        ~Stage() {
            if (p != nullptr) {
                release(p);
                one_pin_release("park", bytes);
            }
        }
    };
    DrvDtoHAsyncFn drv_d2h_async = nullptr;
    DrvHtoDAsyncFn drv_h2d_async = nullptr;
    StreamSyncFn stream_sync = nullptr;
    std::unique_ptr<Stage> stage;
    DrvDtoHFn drv_d2h = nullptr;
    DrvHtoDFn drv_h2d = nullptr;
    RtMemcpyFn rt_copy = nullptr;
    SyncFn sync_fn = nullptr;
    void* kv_base = nullptr;
    uint64_t block_b = 0;

    static DevKvCopy probe(void* base, uint64_t block_bytes, const Rows& rows) {
        DevKvCopy d;
        if (base == nullptr || block_bytes == 0) return d;
        d.kv_base = base;
        d.block_b = block_bytes;
        auto load_fn = [](void* sym, auto& fn) {
            if (sym != nullptr) std::memcpy(&fn, &sym, sizeof(fn));
        };
#ifdef _WIN32
        HMODULE hdrv = GetModuleHandleA("nvcuda.dll");
        if (hdrv == nullptr) hdrv = LoadLibraryA("nvcuda.dll");
        if (hdrv != nullptr) {
            load_fn(reinterpret_cast<void*>(GetProcAddress(hdrv, "cuMemcpyDtoH_v2")), d.drv_d2h);
            load_fn(reinterpret_cast<void*>(GetProcAddress(hdrv, "cuMemcpyHtoD_v2")), d.drv_h2d);
            load_fn(reinterpret_cast<void*>(GetProcAddress(hdrv, "cuCtxSynchronize")), d.sync_fn);
            if (d.drv_d2h != nullptr && d.drv_h2d != nullptr) {
                if (rows[R_PARK_PIN_STAGE] == 1) d.pin_setup([hdrv](const char* nm) { return reinterpret_cast<void*>(GetProcAddress(hdrv, nm)); });
                return d;
            }
            d.drv_d2h = nullptr; d.drv_h2d = nullptr; d.sync_fn = nullptr;
        }
        HMODULE hrt = GetModuleHandleA(nullptr);
        if (hrt != nullptr) {
            load_fn(reinterpret_cast<void*>(GetProcAddress(hrt, "cudaMemcpy")), d.rt_copy);
            load_fn(reinterpret_cast<void*>(GetProcAddress(hrt, "cudaDeviceSynchronize")), d.sync_fn);
            if (d.rt_copy == nullptr) {
                load_fn(reinterpret_cast<void*>(GetProcAddress(hrt, "hipMemcpy")), d.rt_copy);
                load_fn(reinterpret_cast<void*>(GetProcAddress(hrt, "hipDeviceSynchronize")), d.sync_fn);
            }
        }
#else
        void* hdrv = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_NOLOAD);
        if (hdrv == nullptr) hdrv = dlopen("libcuda.so.1", RTLD_LAZY);
        if (hdrv != nullptr) {
            load_fn(dlsym(hdrv, "cuMemcpyDtoH_v2"), d.drv_d2h);
            load_fn(dlsym(hdrv, "cuMemcpyHtoD_v2"), d.drv_h2d);
            load_fn(dlsym(hdrv, "cuCtxSynchronize"), d.sync_fn);
            if (d.drv_d2h != nullptr && d.drv_h2d != nullptr) {
                if (rows[R_PARK_PIN_STAGE] == 1) d.pin_setup([hdrv](const char* nm) { return dlsym(hdrv, nm); });
                return d;
            }
            d.drv_d2h = nullptr; d.drv_h2d = nullptr; d.sync_fn = nullptr;
        }
        void* hrt = dlopen(nullptr, RTLD_LAZY);
        if (hrt != nullptr) {
            load_fn(dlsym(hrt, "cudaMemcpy"), d.rt_copy);
            load_fn(dlsym(hrt, "cudaDeviceSynchronize"), d.sync_fn);
            if (d.rt_copy == nullptr) {
                load_fn(dlsym(hrt, "hipMemcpy"), d.rt_copy);
                load_fn(dlsym(hrt, "hipDeviceSynchronize"), d.sync_fn);
            }
        }
#endif
        return d;
    }
    // Resolve the optional driver functions here. Park may never need a block.
    template <class Find>
    void pin_setup(Find find) {
        auto load_fn = [](void* sym, auto& fn) { if (sym != nullptr) std::memcpy(&fn, &sym, sizeof(fn)); };
        HostAllocFn alloc = nullptr;
        HostFreeFn release = nullptr;
        load_fn(find("cuMemHostAlloc"), alloc);
        load_fn(find("cuMemFreeHost"), release);
        load_fn(find("cuMemcpyDtoHAsync_v2"), drv_d2h_async);
        load_fn(find("cuMemcpyHtoDAsync_v2"), drv_h2d_async);
        load_fn(find("cuStreamSynchronize"), stream_sync);
        if (!alloc || !release || !drv_d2h_async || !drv_h2d_async || !stream_sync) {
            std::fprintf(stderr, "[one-main] park.pin_stage: driver symbols missing, using pageable KV copy\n");
            return;
        }
        stage = std::make_unique<Stage>();
        stage->alloc = alloc;
        stage->release = release;
    }
    bool ready() const {
        return kv_base != nullptr && block_b > 0 && ((drv_d2h != nullptr && drv_h2d != nullptr) || rt_copy != nullptr);
    }
    /* The card sync of a burst of copies. The Keep park port calls it one time before the d2h copies and one time after the h2d copies (unit Q4HOT:
     * the old code made 2 syncs of the whole context for each block). The copies below hold no sync. */
    bool sync() const { return sync_fn == nullptr || sync_fn() == 0; }
    // d2h and h2d: the driver copy to or from pageable host memory returns when the copy is done. The caller holds the sync of the burst (sync()).
    bool d2h(int bid, void* host_dst, size_t n) const {
        if (!ready() || bid < 0 || host_dst == nullptr || n != block_b) return false;
        const uint8_t* src = static_cast<const uint8_t*>(kv_base) + static_cast<size_t>(bid) * static_cast<size_t>(block_b);
        if (drv_d2h != nullptr) {
            if (stage) {   // the DMA to the pinned block, then one host copy to the park buffer
                std::lock_guard<std::mutex> lk(stage->m);
                if (stage->ensure(n)) {
                    if (drv_d2h_async(stage->p, static_cast<uint64_t>(reinterpret_cast<uintptr_t>(src)), n, nullptr) == 0 && stream_sync(nullptr) == 0) {
                        std::memcpy(host_dst, stage->p, n);
                        return true;
                    }
                    stage->fallback("download or stream sync failed");
                }
            }
            return drv_d2h(host_dst, static_cast<uint64_t>(reinterpret_cast<uintptr_t>(src)), n) == 0;
        }
        return rt_copy(host_dst, src, n, 2) == 0;   // 2 = device to host
    }
    bool h2d(int bid, const void* host_src, size_t n) const {
        if (!ready() || bid < 0 || host_src == nullptr || n != block_b) return false;
        uint8_t* dst = static_cast<uint8_t*>(kv_base) + static_cast<size_t>(bid) * static_cast<size_t>(block_b);
        if (drv_h2d != nullptr) {
            if (stage) {   // one host copy to the pinned block, then the DMA to the card
                std::lock_guard<std::mutex> lk(stage->m);
                if (stage->ensure(n)) {
                    std::memcpy(stage->p, host_src, n);
                    if (drv_h2d_async(static_cast<uint64_t>(reinterpret_cast<uintptr_t>(dst)), stage->p, n, nullptr) == 0 && stream_sync(nullptr) == 0) return true;
                    stage->fallback("upload or stream sync failed");
                }
            }
            return drv_h2d(static_cast<uint64_t>(reinterpret_cast<uintptr_t>(dst)), host_src, n) == 0;
        }
        return rt_copy(dst, host_src, n, 1) == 0;   // 1 = host to device
    }
};

// One body of the request room (the admit and the grow). Lifted from the admit lambda of Q/main.cpp:199-214, with the calls of the core.
struct Engine {
    strata_family* fam = nullptr;
    const strata_oc_facts* facts = nullptr;
    Rows rows;
    bool paged = false;
    SessionMem mem;
    Pools pools;
    sv::Slots* slots = nullptr;
    sv::Step* step = nullptr;
    strata::one::MemImages* imgs = nullptr;
    std::FILE* out = stdout;
    std::FILE* log = stderr;
    int max_ctx = 0;
    bool fam_pool_hooks = false;   // review rank 17 item 3: true when the family E2 holds the pool hooks (it promotes by its own plan)
};

int64_t main_kv_reclaim_cb(void* ctx, int64_t need_chunks) {
    Engine* ep = static_cast<Engine*>(ctx);
    if (ep == nullptr || !ep->pools.has_experts() || need_chunks <= 0) return 0;
    return strata::one::mover::reclaim_n(*ep->pools.experts, ep->pools.mv, need_chunks, !ep->paged);
}
int64_t main_kv_stat_cb(void* ctx, int what) {   // review rank 17 item 1: the family reads the expert pool of the core (0 total chunks, 1 mapped chunks, 2 chunk bytes, 3 floor chunks)
    Engine* ep = static_cast<Engine*>(ctx);
    if (ep == nullptr || !ep->pools.has_experts()) return 0;
    if (what == 0) return ep->pools.experts->total_chunks();
    if (what == 1) return ep->pools.experts->mapped_chunks();
    if (what == 2) return (int64_t) ep->pools.experts->granularity();
    if (what == 3) return ep->pools.experts->floor_chunks();
    return 0;
}
// FIX-INK-POOL17 item 3: the idle promote has ONE owner at a time. The family owns it only while its E2 is armed (pool_hooks_held = 1). When it leaves that state, the core takes
// the hooks back (one call with all hooks null) and promotes at idle again. Returns true while the family holds the hooks.
bool pool_hooks_family_holds(Engine& e, strata_family* fam) {
    if (!e.fam_pool_hooks) return false;
    const strata_fam_kv_ops* k = fam != nullptr ? fam->kv_ops : nullptr;
    if (k == nullptr || k->pool_hooks_held == nullptr || k->pool_hooks_held(fam) != 0) return true;
    if (k->set_pool_hooks != nullptr) (void) k->set_pool_hooks(fam, nullptr, nullptr, nullptr, nullptr);
    e.fam_pool_hooks = false;
    std::fprintf(stderr, "[one-main] pool hooks: the family E2 left the armed state; the core promotes at idle again\n");
    return false;
}
int64_t main_kv_promote_cb(void* ctx, uint64_t avail_b) {
    Engine* ep = static_cast<Engine*>(ctx);
    if (ep == nullptr || !ep->pools.has_experts() || avail_b == 0) return 0;
    const uint64_t keep_b = ep->facts != nullptr ? (uint64_t) std::max<double>(0.0, one_reserve_or(ep->facts, 0.0)) : 0ull;
    return strata::one::mover::promote_to_budget(*ep->pools.experts, ep->pools.mv, avail_b, keep_b, 0, /*allow_os_alloc=*/!ep->paged);
}

// The room of a request. 0 = admitted. 1 = refused: err holds the text of the ERR line. A bad data row (rc -1 of the admit rule) is a fault.
int admit_room(Engine& e, const sv::Req& rq, std::string* err) {
    one_admit::AdmitIn in;
    int64_t dev_room = 0;
    std::string w;
    if (!strata_one_dev_read(&in, &dev_room, &w)) { *err = "the card read failed: " + w; return 1; }
    in.facts = e.facts;
    in.log = e.log;
    if (in.owner_min_ram_b == 0) in.owner_min_ram_b = (int64_t) (e.rows[R_OWNER_RAM] * 1073741824.0);   // data rows (the form of Q/main.cpp:206-207)
    if (in.ram_avail_b == 0) in.ram_avail_b = (int64_t) (e.rows[R_PC_RAM] * 1073741824.0);
    if (e.imgs != nullptr && in.ram_avail_b > 0) in.ram_avail_b = std::max<int64_t>(0, in.ram_avail_b - (int64_t) e.imgs->total_bytes());
    const int self = rq.slot;
    int others = 0;
    int64_t max_active_ctx = 0;
    for (int s = 0; s < e.slots->size(); ++s) {
        if (s == self) continue;
        const sv::Req& o = (*e.slots)[s];
        if (!o.active) continue;
        ++others;
        max_active_ctx = std::max<int64_t>(max_active_ctx, (int64_t) o.prompt_len + o.max_new);
    }
    in.active_slots = others;
    in.max_active_ctx = max_active_ctx;
    in.req_ctx = std::min<int64_t>((int64_t) rq.prompt_len + rq.max_new, e.max_ctx);
    in.c_alloc = std::max<int64_t>(in.c_alloc, max_active_ctx);
    int64_t held_all = 0;   // the pool bytes that other requests and this slot hold or will take
    if (e.paged) {
        // The pool room that no other request holds: every allocated physical block once (used_bytes), plus net future growth of other active slots.
        int64_t other_grow = 0;
        std::string cw;
        for (int s = 0; s < e.slots->size(); ++s) {
            if (s == self) continue;
            const sv::Req& o = (*e.slots)[s];
            if (o.active) {
                const int64_t g = e.mem.slot_need_bytes(s, std::min<int64_t>((int64_t) o.prompt_len + o.max_new, e.max_ctx), &cw);
                other_grow += g < 0 ? 0 : g;
            }
        }
        const int64_t need_self = e.mem.slot_need_bytes(self, in.req_ctx, &cw);
        if (need_self < 0) { *err = cw; return 1; }
        const bool slot_open = e.mem.is_open(self);
        in.need_pool_b = need_self;
        held_all = e.mem.used_bytes() + other_grow;
        in.pool_free_b = std::max<int64_t>(0, e.mem.room_bytes() - held_all);
        // FIX-Q4T3B: open_card opened all slots (one_main.cpp:837) and mapped e.mem.room_bytes() inside e.pools.kv at boot;
        // only unmapped pool growth and unopened slot state require new card VRAM.
        in.need_vram_b = std::max<int64_t>(0, in.need_pool_b - in.pool_free_b) + (slot_open ? (int64_t) 0 : (int64_t) e.mem.cfg().state_slot_b);
    }
    one_admit::AdmitOut o = one_admit::admit_request(in);
    if (o.rc < 0) fault("the admit rule refused a data row (the line above names the row)");
    if (!o.admitted && e.paged && e.pools.kv != nullptr && o.why == one_admit::Refuse::kVram && in.need_pool_b > in.pool_free_b) {
        // The pool room is short: the experts give chunks (mem_grow with give_to_kv as its reclaim call), then the rule runs again.
        const int64_t short_b = in.need_pool_b - in.pool_free_b;
        int64_t card_free_b = 0;   // E4-FIX2: mem_grow takes the free value of the CARD; on a pool refusal o.free_b holds the POOL room (one_admit.hpp:126)
        if (one_admit::free_value(in.facts, in.free_b, in.plan_free_b, &card_free_b, in.log) < 0) fault("the admit rule refused a data row (the line above names the row)");
        strata::one::mem_grow(e.mem, *e.pools.kv, short_b, (unsigned long long) std::max<int64_t>(0, card_free_b), (unsigned long long) std::max<int64_t>(0, o.reserve_b),
                              [&](int64_t n) { return e.pools.experts != nullptr ? strata::one::mover::give_to_kv(*e.pools.experts, *e.pools.kv, e.pools.mv, n) : (int64_t) 0; });
        in.pool_free_b = std::max<int64_t>(0, e.mem.room_bytes() - held_all);   // the room is new now: the same rule again
        in.need_vram_b = std::max<int64_t>(0, in.need_pool_b - in.pool_free_b) + (e.mem.is_open(self) ? (int64_t) 0 : (int64_t) e.mem.cfg().state_slot_b);
        o = one_admit::admit_request(in);
        if (o.rc < 0) fault("the admit rule refused a data row (the line above names the row)");
    }
    if (!o.admitted) { *err = "capacity_refused " + o.json; return 1; }
    if (o.n_demote > 0 && (e.pools.has_experts() || e.fam->work == nullptr)) {
        // The coldest slabs go to the lower tier before the request allocates (AdmitOut::n_demote): the expert pool gives the chunks.
        if (!e.pools.has_experts() || strata::one::mover::reclaim_n(*e.pools.experts, e.pools.mv, o.n_demote, !e.paged) < o.n_demote) { *err = "capacity_refused: the demotion of " + std::to_string(o.n_demote) + " slabs failed"; return 1; }
    }
    return 0;
}

// HOT SWAP (unit HS-2): a model to load. The shards (a pack folder is one path), the facts file, the pair file, the tag, and the probe followed by any explicit facts= rows.
struct ModelSpec {
    std::vector<std::string> shards;
    std::string facts, pair, id;
    std::string selected_drafter;   // accepted built-in override, empty for the resolved policy
    std::string bound_drafter;      // effective built-in selection, including a default or off
    std::vector<std::pair<std::string, std::string> > overrides;
};

std::string base_name(const std::string& p) {
    std::string q = p;
    while (q.size() > 1 && q.back() == '/') q.pop_back();
    const size_t k = q.find_last_of('/');
    return k == std::string::npos ? q : q.substr(k + 1);
}

// F2 section 1.2(d). Preserve shard order, sort pack members and qualify each
// basename:bytes with its path and write time. Never open disk on a partial key.
std::string file_ident(const std::vector<std::string>& shards) {
    namespace fs = std::filesystem;
    std::error_code ec;
    std::string id;
    auto path_key = [](const fs::path& path) {
        const std::string name = path.generic_string();
        return std::to_string(name.size()) + ":" + name;
    };
    for (const auto& shard : shards) {
        const fs::path path = fs::canonical(shard, ec);
        if (ec) return {};
        std::vector<fs::path> files;
        if (fs::is_directory(path, ec)) {
            id += "pack=" + path_key(path) + ";";
            fs::recursive_directory_iterator it(path, ec), end;
            while (!ec && it != end) {
                if (it->is_regular_file(ec)) files.push_back(it->path());
                else if (ec || !it->is_directory(ec) || it->is_symlink(ec)) return {};
                if (!ec) it.increment(ec);
            }
            if (ec || files.empty()) return {};
            std::sort(files.begin(), files.end());
        } else if (!ec && fs::is_regular_file(path, ec)) {
            files.push_back(path);
        } else return {};
        id += "files=" + std::to_string(files.size()) + ";";
        for (const auto& file : files) {
            const auto bytes = fs::file_size(file, ec);
            if (ec) return {};
            const auto stamp = fs::last_write_time(file, ec);
            if (ec) return {};
            id += path_key(file) + ":" + std::to_string(bytes) + ";" +
                  std::to_string(stamp.time_since_epoch().count()) + ";";
        }
    }
    return id;
}

bool is_file_or_dir(const std::string& p) {
    struct stat st;
    return ::stat(p.c_str(), &st) == 0 && (S_ISREG(st.st_mode) || S_ISDIR(st.st_mode));
}

// The optional model rows that INFO and SWAPOK tell the front (a row that is not there is not told: the front keeps its own rule for it). One data row of the facts file for each.
struct OptRow { const char* row; const char* name; };
const OptRow kOptRows[] = {
    {"m.default_thinking", "default_thinking"},
    {"m.think_start_token_id", "think_start"},
    {"m.think_end_token_id", "think_end"},
    {"m.hold_token_id", "hold_tok"},
};

// ONE-MAIN-MODES: canonical mode table for CLI modes besides --serve (dispatched to strata_family::run_mode when provided by the linked family).
struct ModeRow {
    const char* flag;
    const char* mode;
};
const ModeRow kModeTable[] = {
    {"--version",          "version"},
    {"--help",             "help"},
    {"-h",                 "help"},
    {"--info",             "info"},
    {"--export-tokenizer", "export-tokenizer"},
    {"--selfcheck",        "selfcheck"},
    {"--bench",            "bench"},
    {"--kld-eval",         "kld-eval"},
    {"--dump-ref",         "dump-ref"},
    {"--pack-info",        "pack-info"},
    {"--profile-run",      "profile-run"},
    {"--spec-eval",        "spec-eval"},
    {"--score",            "score"},
    {"--multi-check",      "multi-check"},
    {"--encode-image",     "encode-image"},
    {"--sampler-test",     "sampler-test"},
    {"--ids",              "ids"},
};
const char* find_cli_mode(int argc, char** argv) {
    for (int i = 1; i < argc; ++i) {
        for (size_t j = 0; j < sizeof(kModeTable) / sizeof(kModeTable[0]); ++j) {
            if (std::strcmp(argv[i], kModeTable[j].flag) == 0) return kModeTable[j].mode;
        }
    }
    return nullptr;
}

}  // namespace

int strata_one_main(int argc, char** argv) {
    strata_family* fam = strata_one_family();
    if (fam != nullptr && fam->run_mode != nullptr) {
        int mode_rc = 0;
        if (fam->run_mode(fam, find_cli_mode(argc, argv), argc, argv, &mode_rc) != 0) return mode_rc;
    }
    Args a;
    std::string why;
    if (!parse_args(argc, argv, &a, &why)) { usage(stderr); fault(why); }
    if (a.help) { usage(stdout); return 0; }
    if (a.shards.empty()) { usage(stderr); fault("no --model shard"); }
    if (a.model_facts.empty()) { usage(stderr); fault("no --model-facts file"); }

    // 2. the data files of the core: ONE resolver (the start and each model swap read them through resolve_model below)
    const char* profile = strata_one_env("STRATA_ONE_PROFILE");
    const char* pc = strata_one_env("STRATA_ONE_PC");
    const char* pair = strata_one_env("STRATA_ONE_PAIR");
    if (profile == nullptr || pc == nullptr || pair == nullptr) fault("STRATA_ONE_PROFILE, STRATA_ONE_PC and STRATA_ONE_PAIR must name the data files of the one core");

    // 3. the family of the build and its start check (the name of the missing row is in the fault line; exit 2)
    if (fam == nullptr) fam = strata_one_family();
    if (fam == nullptr) fault("this build links no family (strata_one_family gave NULL)");

    Engine e;
    e.fam = fam;
    const Rows& R = e.rows;
    ModelSpec cur;   // the model that runs now
    cur.shards = a.shards;
    cur.facts = a.model_facts;
    cur.pair = pair;
    const ModelSpec boot = cur;   // swaps inherit the boot model defaults and use the boot pair unless pair= names another
    strata_oc_facts facts;
    strata_oc_facts_init(&facts);
    const strata_oc_facts* kept = nullptr;   // the facts of the last global resolve (a static object of the core: the pointer stays good across swaps)
    strata_one_facts of;
    std::memset(&of, 0, sizeof(of));
    int max_slots = 0;
    int max_ctx = 0;
    int slot_count = 0;   // 0 until the slot table exists; a swap keeps the count
    strata::one::MemState ms;
    SessionMem::Cfg mc;
    sv::StepConfig sc;

    // The rows of one model: steps 2 to 6b of the start order. A model swap runs it again with the new files. A fault is an exit at the start and an exception in a swap.
    auto resolve_model = [&](const ModelSpec& sp) {
        if (g_swapping) {
            // The resolver only sets switches: a switch of the old model that the new facts do not give would stay in the overlay (strata_one_ov_clear). The overlay is cleared and the entries that
            // the resolver did not write (the alias rows, the drafter rows, the switches that the family wrote) are put back; the resolver writes its rows again below.
            const strata_op_table* old = strata_op_global();
            std::vector<std::pair<std::string, std::string> > other;
            const strata_one_ov_t* ov = strata_one_ov();
            for (int i = 0; i < ov->n; ++i) {
                bool is_row = false;
                for (int j = 0; old != nullptr && j < old->n; ++j)
                    if (std::strcmp(old->a[j].name, ov->a[i].k) == 0) { is_row = true; break; }
                if (!is_row) other.push_back(std::make_pair(std::string(ov->a[i].k), std::string(ov->a[i].v)));
            }
            strata_one_ov_clear();
            for (size_t i = 0; i < other.size(); ++i) strata_one_ov_set(other[i].first.c_str(), other[i].second.c_str());
        }
        // Snapshot order is probe then explicit facts=. Both beat the boot defaults, including on rollback.
        strata_oc_facts extra = {};
        for (const auto& row : sp.overrides) strata_oc_set(&extra, row.first.c_str(), row.second.c_str());
        // A pack supplies a complete stop list. A GGUF may supply only EOS and rely on the data file for EOT.
        const bool single_stop = strata_oc_get(&extra, "m.pack_dir") && strata_oc_get(&extra, "m.eos_token_id") && !strata_oc_get(&extra, "m.eot_token_id");
        auto fallback = [&](const char* key, const char* value) {
            if (!single_stop || std::strcmp(key, "m.eot_token_id") != 0) strata_oc_set_if_absent(&extra, key, value);
        };
        if (fam->boot_facts != nullptr) {
            for (int i = 0; i < fam->boot_facts->n; ++i) fallback(fam->boot_facts->a[i].k, fam->boot_facts->a[i].v);
        }
        if (single_stop) {
            strata_oc_facts base = {};
            if (strata_oc_load_kv(&base, sp.facts.c_str(), "m.", "m.") < 0) {
                strata_oc_facts_free(&extra);
                fault("cannot read model facts " + sp.facts);
            }
            for (int i = 0; i < base.n; ++i) fallback(base.a[i].k, base.a[i].v);
            strata_oc_facts_free(&base);
        }
        strata_oc_facts_free(&facts);
        strata_oc_facts_init(&facts);
        const int rrc = strata_op_resolve_ov(profile, pc, single_stop ? nullptr : sp.facts.c_str(), sp.pair.c_str(), "B", extra.n > 0 ? &extra : nullptr, &facts, strata_op_global(), stderr);
        strata_oc_facts_free(&extra);
        if (rrc != 0) fault("the data files were refused (the lines above name the row)");
        kept = strata_one_params_facts();   // the facts of the last global resolve: the live readers (one_reserve_bytes) read them at each call
        if (kept == nullptr) kept = &facts;
        strata_one_facts_free(&of);
        to_one_facts(kept, &of);
        if (strata_fam_check(fam, &of, stderr) != 0) bail("the family refused the facts (the line above names the row)");

        // 4. the data rows of MAIN
        e.facts = kept;
        e.rows = read_rows(&of);
        max_slots = a.max_slots > 0 ? a.max_slots : (int) R.n(R_SLOTS);
        if (max_slots < 1) fault("no slot table size: give --max-slots N or the row pair.max_slots");
        if (slot_count > 0 && max_slots != slot_count) fault("the pair file gives " + std::to_string(max_slots) + " slots, the slot table of this program has " + std::to_string(slot_count) + " (a swap keeps the slot count)");
        max_ctx = a.max_ctx > 0 ? a.max_ctx : (int) R.n(R_MAX_CTX);
        if (max_ctx < 2) fault("no context size: give --max-context N or the row pair.serve.max_ctx");
        e.max_ctx = max_ctx;
        fam->max_slots = max_slots; fam->max_ctx = max_ctx;   // the 2 port fields of unit PORT-KV, before the spec call

        // 5. the state kinds of the family and the paged KV (E2-PORT-FIX2 open item 2)
        ms = strata::one::MemState();
        g_loaded = fam;   // from here the family may hold its model (spec loads it in some families): every fault below, and the end of the run, close it
        if (!strata::one::mem_state_from_spec(fam, &ms, &why)) fault("the family spec: " + why);
        e.paged = fam->kv_pos_bytes != nullptr;
        if (e.paged && fam->fused_step != nullptr) fault("fused_step with a paged KV is UNVERIFIED until unit I-DSPARK (the fused path makes no prepare call and sets no MEM length)");
        mc = SessionMem::Cfg();
        if (e.paged) {
            if (!R.present[R_ALIGN]) fault("the row pair.kv.align_tokens is missing from the data files (the family pages its KV)");
            mc.align = (int) R.n(R_ALIGN);
            mc.max_slots = max_slots;
            mc.state_slot_b = ms.slot_b;
            mc.engine = "one";
            int fmt_max = -1;
            char w[200];
            for (int f = 0; f < strata::one::kMemFmts; ++f) {   // a family that does not serve a format says so (-1); the highest format that it serves is the limit of the switch
                w[0] = '\0';
                const int64_t b = fam->kv_pos_bytes(fam, f, w, sizeof w);
                if (b >= 1) { mc.pos_b[f] = b; fmt_max = f; }
                else if (f == 0) fault(std::string("kv_pos_bytes refused the format 0: row ") + (w[0] != '\0' ? w : "?"));
            }
            const int kf = strata_kv_fmt(strata_one_env("STRATA_ONE_KV_FMT"), stderr);
            const int fmt_eff = kf >= 0 ? kf : 0;   // unset (-1) and auto (-2): format 0 here (the family has no kind row for auto)
            if (fmt_eff > fmt_max) fault("STRATA_ONE_KV_FMT=" + std::to_string(fmt_eff) + ": the family serves the KV formats up to " + std::to_string(fmt_max) + " only");
            mc.fmt = fmt_eff;
            mc.dev_fmt = fmt_eff;
            mc.min_ctx = strata_kv_min_ctx(&of, R.n(R_KV_MIN_CTX), stderr);
            mc.pfx_floor = (size_t) R.n(R_PFX_FLOOR);
            mc.pfx_tail = (size_t) R.n(R_PFX_TAIL);
            mc.pfx_keep_max = (size_t) R.n(R_PFX_KEEP_MAX);
            mc.pfx_budget_b = (unsigned long long) (R[R_PFX_BUDGET_MIB] * 1048576.0);
            const bool fam_can_img = ms.slot_b == 0 || (ms.image_b == ms.slot_b && fam->save != nullptr && fam->restore != nullptr);
            const bool range_row_ok = R.present[R_KV_RANGE_MIB] || fam->experts != nullptr;
            const bool keep_rows_ok = R.n(R_PFX_STEP) > 0 && R.n(R_PFX_RUNGS) > 0 && R.n(R_PFX_KEEP_MAX) > 0;
            mc.prefix_on = fam_can_img && range_row_ok && keep_rows_ok;
        }

        // 6. the limits of one step
        sc = sv::StepConfig();
        if (R.present[R_VOCAB_UNP] && R.n(R_VOCAB_UNP) > R.n(R_VOCAB)) fault("the row m.vocab_unpadded is above m.vocab");
        sc.vocab = (int) (R.present[R_VOCAB_UNP] ? R.n(R_VOCAB_UNP) : R.n(R_VOCAB));   // the width of one logits row that the family writes (R1: a padded m.vocab would put row 1 and later at the wrong place)
        sc.max_ctx = max_ctx;
        const int chunk_sw = read_chunk_switch();
        // the order of the read chunk (RULING-ILOOP-FINDINGS 2.2 item 2): the switch (a test override), else the pair row, else the row m.reserve.m_forest_cap
        sc.chunk = chunk_sw > 0 ? chunk_sw : (R.present[R_READ_CHUNK] ? (int) R.n(R_READ_CHUNK) : (int) R.n(R_M_CAP));
        sc.read_slot_rows = (int) R.n(R_READ_SLOT_ROWS);
        sc.admit_min = (int) R.n(R_ADMIT_MIN);
        sc.anti_loop = R.n(R_ANTI_LOOP) != 0;
        sc.card_tok = R.n(R_CARD_TOK) != 0;
        sc.hidden = (int) R.n(R_HIDDEN);
        sc.stop_ids.push_back((int32_t) R.n(R_EOS));
        if (R.present[R_EOT]) sc.stop_ids.push_back((int32_t) R.n(R_EOT));
        if (!sc.valid()) fault("the step limits are not valid (m.vocab, m.reserve.m_forest_cap, the context)");

        // 6b. the serve rows (E4 Q-DATA, E34-FIX F1): the numbers of the loop test, the stride of finite_logits and the top-K cap are data rows (pair.serve.*, the keys of sample::serve_row_key).
        //     All 9 rows are required, including top_k_default and last_n_default. A missing or invalid row is named at startup (exit 2).
        {
            std::string w;
            if (strata::one::sample::serve_rows_from_facts(&of, &w) != 0) fault(w);   // the reader of the core: the same one as the Inkling2 path
        }

        // 7. the group main of the STATE line (--check stops after this call)
        strata_one_state_group_via("main");
        strata_one_state_num("main", "max_slots", max_slots);
        strata_one_state_num("main", "max_ctx", max_ctx);
        strata_one_state_num("main", "chunk", sc.chunk);
        if (sc.read_slot_rows > 0) strata_one_state_num("main", "read_slot_rows", sc.read_slot_rows);
        strata_one_state_num("main", "vocab", sc.vocab);
        strata_one_state_num("main", "hidden", sc.hidden);
        strata_one_state_num("main", "stop_ids", (long long) sc.stop_ids.size());
        strata_one_state_num("main", "card_tok", sc.card_tok ? 1 : 0);
        strata_one_state_num("main", "state_rows", ms.n_rows);
        strata_one_state_num("main", "state_slot_b", (long long) ms.slot_b);
        strata_one_state_num("main", "image_b", (long long) ms.image_b);
        strata_one_state_num("main", "paged", e.paged ? 1 : 0);
        if (e.paged) {
            strata_one_state_num("main", "kv_align", mc.align);
            strata_one_state_num("main", "kv_fmt", mc.fmt);
            strata_one_state_num("main", "kv_pos_b", (long long) mc.pos_b[0]);
            if (mc.prefix_on) strata_one_state_num("main", "prefix_on", 1);
        }
        strata_one_state_num("main", "experts", fam->experts != nullptr ? 1 : 0);
        strata_one_state_num("main", "chain", strata_fam_chain_valid(fam) ? 1 : 0);
    };
    resolve_model(cur);
    if (a.check) {
        strata_one_state_emit(stdout);
        std::printf("strata-one --check: ok (max_slots %d, max_ctx %d, chunk %d)\n", max_slots, max_ctx, sc.chunk);
        return 0;
    }

    // The objects of the program (they live for the whole run; a model swap sets them again, it makes no new one): the slots, the commands, the step, the keeper, the drafter pass and the plan.
    slot_count = max_slots;
    sv::Slots slots(max_slots, (uint64_t) R.n(R_SEED));
    e.slots = &slots;
    sv::Commands cmds(slots, fam, stdout, stderr, max_ctx);
    sv::Step step(fam, stdout, stderr, sc);
    e.step = &step;
    DevKvCopy dkv;   // The park callbacks borrow it. Drop its pin before closing the model and reading the swap ledger.
    sv::Keep keep(slots, fam, stdout, stderr);
    strata::one::MemImages imgs;
    e.imgs = &imgs;
    sv::Draft draft(step, fam, stdout, stderr);
    std::unique_ptr<one_chain::chain> chain;
    struct LpDel { void operator()(one_lookup_port* p) const { one_lp_free(p); } };
    std::unique_ptr<one_lookup_port, LpDel> lookup;
    sv::SchedPlan sched;
    strata_reader rd;
    std::memset(&rd, 0, sizeof(rd));
    bool rd_open = false;    // the reader is open
    std::string drafting = "off";
    std::string want_draft_arg;
    std::string want_draft_id;
    ModelSpec pending;       // the model of the SWAP_MODEL line that waits
    typedef std::function<bool(const std::string&, bool, std::string&)> BeginFn;
    typedef std::function<bool(double, std::string&)> RunFn;
    BeginFn begin_model;     // the swap of the model (set below, before the first wire_model call)
    RunFn run_model;
    BeginFn core_begin_drafter;
    RunFn core_run_drafter;
    long long pin_start_b = 0;
    long long vram_boot_mib = -1;

    // The free card memory now in MiB (-1: the read failed).
    auto vram_free_mib = [&]() -> long long {
        one_admit::AdmitIn in;
        int64_t room = 0;
        std::string w;
        if (!strata_one_dev_read(&in, &room, &w)) return -1;
        return (long long) (in.free_b / 1048576);
    };

    // 8. the card side: the file, family.open, the pools, the block table, the slots. The start and each model swap use it.
    auto open_card = [&](const ModelSpec& sp) {
        if (strata_one_open_reader(sp.shards, &rd, &why) != 0) fault("the model file: " + why);
        rd_open = true;
        {
            char w[256];
            w[0] = '\0';
            if (fam->open(fam, &rd, w, sizeof w) != 0) fault(std::string("family.open: ") + (w[0] != '\0' ? w : "refused"));
        }
        if (fam->experts != nullptr) {
            // The pools: the experts of the family in one VmmPool, the KV in another (mem_grow and give_to_kv move the chunks). Rule of the start: one_pool_start_n.
            char w[200];
            w[0] = '\0';
            if (e.pools.mv.bind(fam, w, sizeof w) != 0) fault(std::string("family.experts: the call or the row ") + w + " is not valid");
            int slots_max = 0;
            if (one_pool_slots_allowed(kept, ONE_POOL_SLOTS_PARENT, &slots_max, stderr) != 0) fault("the row pair.pool.slots_max is bad");
            unsigned long long min_keep = 0;
            const int pm = one_pool_start_n(strata_one_env("STRATA_ONE_PLACE_POOL"), strata_one_env("STRATA_ONE_PLACE_POOL_MIN_MIB"), max_slots, slots_max,
                                            strata::core::vmm_available() ? 1 : 0, R.n(R_POOL_MIN_MIB), &min_keep);
            if (pm == ONE_POOL_ELASTIC) {
                strata::one::mover::Dims d;
                d.n_layers = (int) strata_one_fact_num(&of, "m.num_hidden_layers", 0);
                d.n_experts = (int) strata_one_fact_num(&of, "m.n_routed_experts", 0);
                d.top_k = (int) strata_one_fact_num(&of, "m.num_experts_per_tok", 0);
                if (d.n_layers < 1 || d.n_experts < 1 || d.top_k < 1) fault("the rows m.num_hidden_layers, m.n_routed_experts and m.num_experts_per_tok are needed for the expert pool");
                uint64_t total = 0;
                for (int i = 0; i < e.pools.mv.n_rows; ++i) total = std::max<uint64_t>(total, e.pools.mv.rows[i].body_off + e.pools.mv.rows[i].body_bytes);
                e.pools.experts.reset(new strata::one::VmmPool());
                uint64_t init_b = 0;
                if (R.present[R_POOL_INIT_MIB]) {
                    init_b = (uint64_t) (R[R_POOL_INIT_MIB] * 1048576.0);   // explicit pair.pool.init_mib override
                } else {
                    one_admit::AdmitIn pool_in;
                    int64_t pool_room_b = 0;
                    if (!strata_one_dev_read(&pool_in, &pool_room_b, &why)) fault("the card read failed: " + why);
                    init_b = one_pool_init_bytes(kept, total, (unsigned long long) (pool_room_b > 0 ? pool_room_b : 0), max_slots, max_ctx);
                }
                if (!strata::one::mover::init_pool(*e.pools.experts, e.pools.mv, d, total, init_b, min_keep)) fault("the expert pool did not start (family.experts rows or the virtual memory)");
                fam->expert_base = (void*) e.pools.experts->base();   // before the first copy call: the offsets of the copy calls count from it
                int bad_key = -1;
                const int64_t filled = strata::one::mover::first_fill(*e.pools.experts, e.pools.mv, &bad_key);
                if (filled < 0) fault("the expert pool: the first copy of the expert key " + std::to_string(bad_key) + " to the card failed (family.experts h2d_reload)");
                std::fprintf(stderr, "[one-main] expert pool: %llu bytes in the range, %llu mapped, %lld of %d experts on the card\n", (unsigned long long) total,
                             (unsigned long long) e.pools.experts->mapped_bytes(), (long long) filled, e.pools.mv.n_rows);
            } else {
                std::fprintf(stderr, "[one-main] no expert pool (%s): family.expert_base is NULL\n",
                             pm == ONE_POOL_NO_SLOTS ? "the slot count is above the row pair.pool.slots_max" : pm == ONE_POOL_NO_VMM ? "the card has no virtual memory" : "the switch STRATA_ONE_PLACE_POOL is not elastic");
            }
        }
        // The card room is read AFTER family.open and after the expert pool mapped its start bytes: the KV pool maps what is left (ruling ESC-Q-EXP hole H3).
        one_admit::AdmitIn probe;
        int64_t room_b = 0;
        if (!strata_one_dev_read(&probe, &room_b, &why)) fault("the card read failed: " + why);
        {   // The KV range of the core: for the elastic expert pool (as before) and for each family that pages its KV (ruling ESC-Q-MEM section 3).
            const bool kv_must = e.paged && e.pools.experts != nullptr;
            const bool kv_can = e.paged && strata::core::vmm_available() && R.present[R_KV_RANGE_MIB];
            if (kv_must || kv_can) {
                e.pools.kv.reset(new strata::one::VmmPool());
                strata::one::PoolConfig kc;
                if (!e.pools.kv->init_vmm((uint64_t) (R[R_KV_RANGE_MIB] * 1048576.0), (uint64_t) std::max<int64_t>(0, room_b), std::vector<strata::one::PoolSlot>(), kc)) fault("the KV pool did not start (the rows pair.kv.range_mib and the card room)");
                room_b = (int64_t) e.pools.kv->mapped_bytes();
            } else if (e.paged) {
                std::fprintf(stderr, "[one-main] no KV range (%s): family.kv_base is NULL\n", strata::core::vmm_available() ? "the row pair.kv.range_mib is missing" : "the card has no virtual memory");
            }
        }
        if (e.paged) {
            if (fam->kv_base == nullptr && (e.pools.kv == nullptr || e.pools.kv->base() == 0)) mc.prefix_on = false;
            if (mc.prefix_on) {
                if (ms.image_b > 0) {
                    const int64_t avail_ram = probe.ram_avail_b > 0 ? probe.ram_avail_b : (int64_t) (R[R_PC_RAM] * 1073741824.0);
                    const int64_t owner_min = probe.owner_min_ram_b > 0 ? probe.owner_min_ram_b : (int64_t) (R[R_OWNER_RAM] * 1073741824.0);
                    if (avail_ram > 0) {
                        const uint64_t free_ram = avail_ram > owner_min ? (uint64_t) (avail_ram - owner_min) : 0;
                        const size_t fit = (size_t) (free_ram / ms.image_b);
                        mc.pfx_keep_max = std::min(mc.pfx_keep_max, fit);
                        if (mc.pfx_keep_max == 0) mc.prefix_on = false;
                    }
                }
                if (mc.prefix_on && room_b > 0 && mc.pfx_budget_b > (unsigned long long) room_b)
                    mc.pfx_budget_b = (unsigned long long) room_b;
                if (mc.prefix_on) imgs.bind(&mc, fam, ms.image_b);
            }
            mc.room_b = room_b;
            mc.experts_fixed = e.pools.has_experts() && e.pools.experts->all_resident_fixed();
            if (!e.mem.init(mc, &why)) fault("the block table: " + why);
            fam->kv_table = &e.mem;   // before the first slot_open (E2-PORT-FIX2 open item 2)
            fam->kv_base = e.pools.kv != nullptr ? (void*) e.pools.kv->base() : nullptr;
        }
        if (e.paged)
            for (int s = 0; s < max_slots; ++s)
                if (!e.mem.open_slot(s, max_ctx, &why)) fault("the block table slot " + std::to_string(s) + ": " + why);
        if (slots.open(fam, g_swapping ? stderr : stdout) != 0) { std::fflush(stdout); if (g_swapping) throw SwapFail{"the family refused a slot (the line ERR alloc_slot on stderr names it)"}; strata_one_fatal_exit(1); }   // in a swap the wire holds one SWAPERR and no ERR line before it
        if (!e.paged && fam->kv_ops != nullptr && fam->kv_ops->set_pool_hooks != nullptr && e.pools.has_experts()) {
            if (fam->kv_ops->set_pool_hooks(fam, &main_kv_reclaim_cb, &main_kv_promote_cb, &main_kv_stat_cb, &e) != 0)
                fault("the family refused the pool hooks: its pool totals differ from the core pool (the line [ink-e2] FAULT pool totals names both)");   // FIX-INK-POOL17 item 1
            e.fam_pool_hooks = true;   // review rank 17 item 3: the family promotes with its own plan (margins, KV room); the idle hook does not promote blind
        }
        // U-CORE-HOOKS: the VRAM guard of the core starts here, one time for each family, at the start and at each swap (the rows pair.vram_guard.* of the open model). STRATA_ONE_VRAM_GUARD unset: nothing is read or printed.
        // A guard that has no card read never stops the engine (the STATE group vram_guard says why); a bad switch is a fault with exit 2 (the one rule of env::bad).
        (void) strata::one::vg::vram_guard_start("one", 0, &vg_card_mem, nullptr);
    };

    // The old model goes (a swap): nothing of it is used after this call. The drafters first (they point at the objects that die here), then the lane, the family, the pools and the file.
    // The family closes when spec ran (g_loaded), also when open did not work: a family that loads in spec holds its model from then on.
    auto close_model = [&]() {
        if (g_loaded == nullptr && !rd_open) return;
        if (std::unique_ptr<strata::one::lane::Lane>& ln = strata::one::lane::the_lane()) ln->drain();   // no CPU lane job may use the old model
        keep.park = sv::ParkStore{};   // release port captures before closing the family, including failed opens
        draft.clear();
        draft.hooks = {};
        draft.cfg = {};
        step.hooks.read_queued = nullptr;   // the wrapper of the lookup holds a raw pointer to it
        lookup.reset();
        chain.reset();
        if (fam->kv_ops != nullptr && fam->kv_ops->set_pool_hooks != nullptr) { fam->kv_ops->set_pool_hooks(fam, nullptr, nullptr, nullptr, nullptr); e.fam_pool_hooks = false; }
        dkv = DevKvCopy{};
        close_loaded();
        imgs.clear();
        if (strata_one_route()->tier_route) strata_one_route()->tier_route = "none";
        fam->expert_base = nullptr;
        fam->kv_base = nullptr;
        fam->kv_table = nullptr;
        e.pools.experts.reset();
        e.pools.kv.reset();
        e.pools.mv = strata::one::mover::Mover();
        if (fam->post_close_reset != nullptr) fam->post_close_reset(fam);   // release VmmPools before any CUDA device context reset
        if (rd_open && rd.close != nullptr) rd.close(&rd);
        rd_open = false;
        std::memset(&rd, 0, sizeof(rd));
        one_admit::reset_work_live_state();   // release live swap/grow flags before next model init
    };

    // The resolver or accepted target supplies the policy. Draft reports the
    // activated sequence independently, including fused-only implementations.
    auto publish_drafter = [&](const char* policy) {
        const bool enabled = policy && *policy && std::strcmp(policy, "off") != 0;
        strata_one_state_want("drafter", "active", enabled ? "1" : "0");
        if (fam->strict_chain_kind) strata_one_state_want_exact("drafter", "kind", enabled ? policy : "off");
        strata_one_state_group_via("drafter");
        strata_one_state_num("drafter", "active", draft.on);
        strata_one_state_str("drafter", "kind", drafting.c_str());
        // Families with their own request checkpoint still need a decision
        // before a model swap commits. Do not emit an extra checkpoint.
        if (g_swapping && !fam->strict_chain_kind && enabled != draft.on) {
            const char* strict = strata_one_env_read("STRATA_ONE_STRICT");
            if (strict && std::strcmp(strict, "1") == 0) bail("strict drafter.active mismatch after model bind");
        }
    };

    // Rebuild from the base hook on every selection. A disabled lookup has
    // no prompt feed and a restored one starts with fresh per-slot stamps.
    auto bind_read_queued = [&](bool feed_lookup) {
        step.hooks.read_queued = [&draft](sv::Req& r) { if (draft.hooks.read_end) draft.hooks.read_end(r.slot, r.prompt_len); };   // ID3 U-MAIN: the old df2_read_end (ink_serve.h:1606); the family sets the hook in serve_bind
        if (lookup && feed_lookup) {
            auto prev_rq = step.hooks.read_queued;
            std::vector<double> lk_seen(static_cast<size_t>(max_slots), -1.0);
            step.hooks.read_queued = [prev_rq, lk = lookup.get(), lk_seen](sv::Req& r) mutable {
                if (prev_rq) prev_rq(r);
                if (r.slot >= 0 && r.slot < static_cast<int>(lk_seen.size()) && lk_seen[static_cast<size_t>(r.slot)] != r.t_start) {
                    lk_seen[static_cast<size_t>(r.slot)] = r.t_start;
                    if (!r.prompt_ids.empty()) one_lp_append(lk, r.slot, r.prompt_ids.data(), r.prompt_ids.size());
                }
            };
        }
    };

    // 9. the model part of the serve loop: the keeper, the park layer, the drafters, the bind call of the family, the plan. The start and each model swap use it.
    auto wire_model = [&](ModelSpec& sp) {
        slots.set_default_seed((uint64_t) R.n(R_SEED));   // the seed of a request that sends none is a row of the model
        cmds.max_ctx = max_ctx;
        cmds.hidden = sc.hidden;
        step.cfg = sc;
        step.mem = e.paged ? &e.mem : nullptr;
        step.copy_block = {};
        step.hooks.read_take = {};
        if (e.paged && mc.prefix_on && fam->kv_base != nullptr) {
            uint8_t* const kv_base = static_cast<uint8_t*>(fam->kv_base);
            const int kv_fmt = e.mem.cfg().dev_fmt >= 0 ? e.mem.cfg().dev_fmt : e.mem.cfg().fmt;
            const uint64_t block_b = (uint64_t) e.mem.block_bytes(kv_fmt);
            step.copy_block = [kv_base, block_b](int src, int dst) -> bool {
                if (src < 0 || dst < 0 || block_b == 0) return false;
                return strata::core::vmm_copy_d2d(kv_base + (size_t) dst * block_b,
                                                  kv_base + (size_t) src * block_b, block_b);
            };
            step.hooks.read_take = [&keep, &slots](sv::Req& r, int take) { return keep.limit_take(r, take, slots.count_active()); };
        }
        sv::KeepConfig kcfg;
        kcfg.ckpt_min_prompt = (int) R.n(R_CKPT_MIN);
        kcfg.ckpt_slots = R.present[R_CKPT_SLOTS] && R.n(R_CKPT_SLOTS) > 0 ? (int) R.n(R_CKPT_SLOTS) : 1;
        kcfg.ckpt_end_skip = R.present[R_CKPT_END_SKIP] && R.n(R_CKPT_END_SKIP) > 0 ? 1 : 0;
        kcfg.pfx_step = (int) R.n(R_PFX_STEP);
        kcfg.pfx_rungs = (int) R.n(R_PFX_RUNGS);
        kcfg.pfx_tail = (int) R.n(R_PFX_TAIL);
        kcfg.pfx_floor = (int) R.n(R_PFX_FLOOR);
        kcfg.pfx_pin_min = (int) R.n(R_PFX_PIN_MIN);
        kcfg.pfx_keep_max = (int) R.n(R_PFX_KEEP_MAX);
        kcfg.pfx_budget_b = (uint64_t) (R[R_PFX_BUDGET_MIB] * 1048576.0);
        kcfg.max_defer = (size_t) R.n(R_MAX_DEFER);
        if (!keep.init(kcfg, &why)) fault("the keeper: " + why);
        keep.clear_share();
        if (e.paged) keep.bind_mem(e.mem, max_ctx);
        const char* dkind = strata_dr_env_drafter();
        {
            sv::ParkConfig pcfg;
            const char* dir = strata_one_env("STRATA_ONE_PFX_DISK");
            pcfg.dir = dir != nullptr ? dir : "";
            pcfg.cap_default = (int64_t) (R[R_PARK_CAP] * 1048576.0);
            pcfg.ram_bytes = (int64_t) (R[R_PARK_RAM] * 1048576.0);
            if (R[R_PARK_RAM] < 0) {   // -1: the old sizing of the program (#3493) from the free RAM now that the model is loaded; the rows say how
                sv::ParkAutoRows ar;
                ar.pct = R.n(R_PARK_AUTO_PCT); ar.cap_mib = R.n(R_PARK_AUTO_CAP);
                ar.min_mib = R.n(R_PARK_AUTO_MIN); ar.step_mib = R.n(R_PARK_AUTO_STEP);
                // The floor is the owner floor of the core (the card read, else the row owner.min_avail_ram_gb; the form of admit_room). The RAM is the LIVE MemAvailable now that the model is loaded
                // (core/one_store.hpp mem_available_bytes). A reading that is not known gives 0 (off), as in the old rule. The static row pc.mem.avail_gb is a sample from before the load: it is never used here.
                one_admit::AdmitIn rd;
                int64_t rd_room = 0;
                std::string rd_why;
                const bool rd_ok = strata_one_dev_read(&rd, &rd_room, &rd_why);
                const int64_t floor_b = rd_ok && rd.owner_min_ram_b > 0 ? rd.owner_min_ram_b : (int64_t) (R[R_OWNER_RAM] * 1073741824.0);
                const uint64_t live_b = strata::one::tier::mem_available_bytes();
                const int64_t mib = sv::park_auto_live_mib(live_b, floor_b >> 20, ar);
                pcfg.ram_bytes = mib * 1048576;
                if (live_b == ~uint64_t{0}) std::fprintf(stderr, "[one-main] conversation cache sized from the live free RAM (pair.park.ram_mib = -1): the RAM reading is not known: off\n");
                else std::fprintf(stderr, "[one-main] conversation cache sized from the live free RAM (pair.park.ram_mib = -1): %lld MiB (MemAvailable %lld MiB, floor owner.min_avail_ram_gb %lld MiB, rows pair.park.auto_*)\n", (long long) mib, (long long) (live_b >> 20), (long long) (floor_b >> 20));
            }
            pcfg.min_tokens = (int) R.n(R_PARK_MIN);
            pcfg.set_oversize_keep_row((double) R.n(R_PARK_OVERSIZE));
            const char* arch = strata_one_get_any(&of, "m.arch");
            const char* name = strata_one_get_any(&of, "m.model.name");
            std::string ident;
            if (arch != nullptr) ident += std::string(arch) + ";";
            if (name != nullptr) ident += std::string(name) + ";";
            // A family can replace the whole ParkConfig in serve_bind. The model
            // key belongs to the store and applies to that final port too.
            ident += "draft=" + std::string(dkind ? dkind : "") + ";";
            keep.park.model_identity = [ident, shards = sp.shards]() {
                const auto files = file_ident(shards);
                return files.empty() ? std::string() : ident + files;
            };
            if (e.paged) {
                const int kv_fmt = e.mem.cfg().dev_fmt >= 0 ? e.mem.cfg().dev_fmt : e.mem.cfg().fmt;
                const uint64_t block_b = (uint64_t) e.mem.block_bytes(kv_fmt);
                dkv = DevKvCopy::probe(fam->kv_base, block_b, R);
                if (dkv.ready() && fam->save != nullptr && fam->restore != nullptr && fam->slot_reset != nullptr) {
                    const sv::ParkPort pp = keep.paged_park_port(
                        ident, e.mem, max_ctx,
                        [&dkv](int bid, void* dst, size_t n) { return dkv.d2h(bid, dst, n); },
                        [&dkv](int bid, const void* src, size_t n) { return dkv.h2d(bid, src, n); },
                        [&dkv]() { return dkv.sync(); });
                    (void) keep.park.start(pp, pcfg, nullptr, stderr);
                } else {
                    std::fprintf(stderr, "[one-serve] conversation cache: the family pages its KV and gives no ParkPort (one_serve_keep.hpp:41-43): not used\n");   // the whole-image port would park no KV byte, and Keep::reuse would read on the KV of the last conversation of the slot
                }
            } else {
                (void) keep.park.start(keep.family_park_port(ident), pcfg, nullptr, stderr);
            }
        }
        // the drafter pass (S3): the chain drafter of the family when the switch names a kind; the hooks draft and after_pass go together
        step.hooks.req_ending = nullptr;   // a swap: the hook of the old plan; it is set again below when the row pair.sched.ser is 1
        draft.on = false;
        drafting = "off";
        want_draft_arg.clear();
        want_draft_id.clear();
        bool has_lookup = false;
        bool lookup_first = false;
        if (dkind != nullptr && dkind[0] != '\0') {
            char apath[1024];
            std::FILE* af = strata_one_alias_path_run(apath, sizeof apath) ? std::fopen(apath, "rb") : nullptr;
            if (af != nullptr) {
                std::fclose(af);
                strata_dr_cfg dcfg;
                if (strata_dr_cfg_load(&dcfg, stderr) != 0) bail("the drafter rows were refused (the lines above name the row)");
            }
            std::string fam_kind;
            const bool has_chain = strata_fam_chain_valid(fam) != 0;
            int ntok = 0;
            for (const char* p = dkind;;) {
                const char* c = std::strchr(p, ',');
                const size_t tlen = c != nullptr ? static_cast<size_t>(c - p) : std::strlen(p);
                if (tlen == 0 || ++ntok > STRATA_DR_MAX_KINDS) fault(std::string("bad STRATA_ONE_DRAFTER list \"") + dkind + "\"");
                const std::string tok(p, tlen);
                if ((tok == "lookup" && has_lookup) || tok == fam_kind)
                    fault(std::string("bad STRATA_ONE_DRAFTER list \"") + dkind + "\"");
                if (tok == "lookup") {
                    if (!has_lookup && fam_kind.empty()) lookup_first = true;
                    has_lookup = true;
                } else if (has_chain && (!fam->drafter_kind || tok != fam->drafter_kind)) {
                    fault("unsupported_drafter: " + tok);
                } else if (fam_kind.empty()) {
                    fam_kind = tok;
                }
                if (c == nullptr) break;
                p = c + 1;
            }
            // ID3 U-MAIN (RULING-ID3-UNITS.md section 3): a family drafts through its 3 chain calls (the chain object, Draft::add) or through its fused calls (fused_step, fused_forest: the core Draft::fused paths). It needs one of the two.
            if (!fam_kind.empty() && !has_chain && fam->fused_step == nullptr) fault(std::string("STRATA_ONE_DRAFTER=") + dkind + ": the family gives not all 3 chain calls and no fused_step");
            auto row = [&](const char* key, double lo, double hi) -> long long {
                const char* t = strata_one_get_any(&of, key);
                double d = 0.0;
                if (t == nullptr) fault(std::string("the row ") + key + " is missing from the data files (a drafter is on)");
                if (!strata_one_fact_dbl(&of, key, &d) || d < lo || d > hi) fault(std::string("the row ") + key + " is \"" + t + "\", not a number in " + std::to_string((long long) lo) + " .. " + std::to_string((long long) hi));
                return (long long) d;
            };
            if (has_chain && !fam_kind.empty()) {
                one_chain::cfg cc;
                cc.max_slots = max_slots;
                cc.win_cap = (int) row("pair.draft.win_cap", 2, 4096);
                cc.profile_path = profile;
                cc.engine = "one";
                cc.kind = fam->drafter_kind;
                cc.rows_default = row("m.reserve.m_forest_cap", 1, 1 << 20);
                cc.per_tok_default = row("pair.draft.verify_tok_b", 0, 1e12);
                strata_dr_needs fn;
                std::memset(&fn, 0, sizeof fn);
                fn.n_taps = (int) row("m.drafter.tap_n", 1, STRATA_DR_MAX_TAPS);
                for (int t = 0; t < fn.n_taps; ++t) fn.tap_ids[t] = t;
                fn.tap_width = (int) row("m.drafter.tap_width", 1, 1 << 24);
                fn.tap_positions = 1;
                fn.vocab_size = sc.vocab;
                fn.hidden_size = sc.hidden;
                fn.kv_bytes_pos = e.paged ? (uint64_t) mc.pos_b[0] : 0;
                if (e.pools.has_experts() && !e.paged && e.pools.experts->granularity() > 0) {
                    double hd_mib = 0.0;
                    if (strata_oc_get_dbl(kept, "pair.df2.init_headroom_mib", &hd_mib) && hd_mib > 0.0) {
                        one_admit::AdmitIn din;
                        int64_t droom = 0;
                        std::string dw;
                        if (strata_one_dev_read(&din, &droom, &dw) && din.free_b >= 0) {
                            const int64_t want_b = (int64_t) (hd_mib * 1048576.0) + (int64_t) one_reserve_or(kept, 0.0);
                            const uint64_t g = e.pools.experts->granularity();
                            if (din.free_b < want_b && g > 0) {
                                const int64_t n_ch = (want_b - din.free_b + (int64_t) g - 1) / (int64_t) g;
                                (void) strata::one::mover::reclaim_n(*e.pools.experts, e.pools.mv, n_ch, /*release_to_os=*/true);
                            }
                        }
                    }
                }
                chain.reset(new one_chain::chain(fam, const_cast<strata_oc_facts*>(kept), cc, stderr));
                if (chain->open(fn, nullptr) != 0) bail("the chain drafter did not open (the lines above name the cause)");
                if (chain->on_regime(max_slots, max_ctx, -1) < 0) bail("the chain drafter refused the regime (the lines above name the cause)");
            }
            draft.cfg.max_draft = (int) row("pair.draft.max_draft", 1, STRATA_DR_MAX_TREE - 1);
            draft.cfg.head_tree = (int) row("pair.draft.head_tree", 1, 1 << 20);
            draft.cfg.head_fused = (int) row("pair.draft.head_fused", 1, 1 << 20);
            const int mb = strata_dr_max_batch();
            draft.cfg.forest = (int) row("pair.draft.forest", 0, mb > 0 ? mb : (1 << 20));
            {   // the optional row pair.draft.read_first (0 or 1; absent = 0 = the old rule): the plain pass while a slot reads (core/one_serve_draft.hpp DraftConfig::read_first)
                double rf = 0.0;
                const char* rt = strata_one_get_any(&of, "pair.draft.read_first");
                if (rt != nullptr && (!strata_one_fact_dbl(&of, "pair.draft.read_first", &rf) || (rf != 0.0 && rf != 1.0)))
                    fault(std::string("the row pair.draft.read_first is \"") + rt + "\", not 0 or 1");
                draft.cfg.read_first = rf != 0.0;
            }
            if (has_lookup && (fam->verify_max == 0 || fam->verify_max >= 2)) {
                const int lkt_min = one_lp_lkt_min();
                const int lkt_max = std::max(lkt_min, draft.cfg.max_draft);
                lookup.reset(one_lp_open("suffix", lkt_min, lkt_max, 0, max_slots));
                if (!lookup) fault("one_lp_open(suffix) failed");
            }
            auto add_chain = [&]() {
                if (chain) {
                    draft.cfg.tap_elem_bytes = (int) row("m.drafter.tap_elem_bytes", 0, 1 << 20);
                    draft.add(chain->port(), chain->batch(), fam->drafter_kind);
                }
            };
            auto add_lookup = [&]() {
                if (lookup) draft.add(&lookup->base);
            };
            if (lookup_first) { add_lookup(); add_chain(); }
            else { add_chain(); add_lookup(); }
            draft.cfg.allow_fused = !lookup || !lookup_first;
            draft.on = true;
            drafting = dkind;
            if (fam->fused_step && fam->drafter_kind && fam_kind == fam->drafter_kind)
                draft.fused_kind = fam->drafter_kind;
        }
        keep.swap.begin_drafter = {};
        keep.swap.run_drafter = {};
        // U2b PORT-BIND (RULING-ISEAM-HOLES 1.2): the ONE optional port call that binds the lever calls of the family to Keep and Draft. Keep is initialized, the drafter port is added, the serve loop has not started.
        if (fam->serve_bind != nullptr) { char w[256]; w[0] = '\0'; if (fam->serve_bind(fam, &keep, &draft, w, sizeof w) != 0) fault(std::string("family.serve_bind: ") + (w[0] != '\0' ? w : "refused")); }
        if (keep.swap.begin_model.target<Own<BeginFn> >() == nullptr) keep.swap.begin_model = Own<BeginFn>{&begin_model};   // after serve_bind: a family cannot replace the swap of the model (it sets begin_drafter and run_drafter only); the bind call of each swap comes here again
        if (keep.swap.run_model.target<Own<RunFn> >() == nullptr) keep.swap.run_model = Own<RunFn>{&run_model};
        // KEEP-ONE (Ruling AL.1 C2 form b, AN.2 item 4; KEEPREVIEW H5, O-07.4, O-08.1): single core bind point for non-paged families; driven strictly by keep.cfg data rows (zero fallback constants; respects serve_bind disablement).
        if (!e.paged && !keep.share.adopt && keep.park.port_ready() && keep.cfg.pfx_keep_max > 0 && keep.cfg.pfx_budget_b > 0) {
            keep.bind_park_share(keep.cfg.pfx_keep_max, keep.cfg.pfx_budget_b);
        }
        if (!e.paged && keep.share.keep && (keep.cfg.pfx_step > 0 || fam->save_inside == nullptr) && !step.hooks.read_take) {
            step.hooks.read_take = [&keep, &slots](sv::Req& r, int take) { return keep.limit_take(r, take, slots.count_active()); };
        }
        if (lookup && !lookup_first) draft.move_to_back(&lookup->base);
        if (e.paged) {
            draft.hooks.prepare = [&e](int slot, int64_t pos0, int n) { std::string w; return e.mem.prepare_write(slot, pos0, n, e.step->copy_block, &w); };
            draft.hooks.commit = [&e](int slot, int64_t pos0, int n_keep) { std::string w; return strata::one::mem_commit(e.mem, e.fam, slot, pos0, n_keep, &w); };
        }
        const bool core_swap = !keep.swap.begin_drafter && !keep.swap.run_drafter;
        if (!core_swap && !sp.bound_drafter.empty()) bail("cannot restore the built-in drafter");
        if (core_swap) {
            drafting = draft.bind_kinds(lookup ? &lookup->base : nullptr, lookup_first);
            // Only rollback has a previous binding. Reapply it to the fresh
            // ports without changing their configured priority for a later on.
            if (!sp.bound_drafter.empty()) {
                if (!draft.supports(sp.bound_drafter)) bail("cannot restore drafter " + sp.bound_drafter);
                if (drafting != sp.bound_drafter) drafting = draft.select_kind(sp.bound_drafter, max_slots);
                if (drafting != sp.bound_drafter) bail("restored drafter selection failed");
            }
            sp.bound_drafter = drafting;
            if (dkind || !sp.selected_drafter.empty() || sv::strict_enabled(fam) || strata_one_state_get("drafter", "active"))
                publish_drafter(sp.selected_drafter.empty() ? dkind : sp.selected_drafter.c_str());
            keep.swap.begin_drafter = core_begin_drafter;
            keep.swap.run_drafter = core_run_drafter;
        }
        bind_read_queued(!core_swap || draft.has_lookup());
        // U13 CORE-SER (RULING-L-DPSSER.md 3): the serial slice. The 2 optional rows set the object; no row = ser 0 = the parent loop. The bind call is the one that the family gave to the drafter hooks.
        // A swap: the plan starts new (all its fields: the counters, the lead, the K cap), the hook req_ending too.
        sched = sv::SchedPlan();
        sched.ser = (int) R.n(R_SCHED_SER);
        sched.slice = (int) R.n(R_SCHED_SLICE);
        sched.bind = draft.hooks.bind;
        if (sched.ser == 1 && !sched.bind) fault("the row pair.sched.ser is 1, but the family gave no bind call (the serve_bind call must set the bind hook of the drafter)");
        sched.keep = (int) R.n(R_SCHED_KEEP); sched.resident = draft.hooks.resident;   // ID3 U-MAIN: the K cap and the read-first pick of SchedPlan::keep_k (0 = off); resident = the hook of the family
        if (sched.keep > 0 && !sched.bind) fault("the row pair.sched.keep is above 0, but the family gave no bind call (the serve_bind call must set the bind hook of the drafter)");
        if (sched.ser == 1) step.hooks.req_ending = [&sched](sv::Req& r, const char*) { sched.end(r.slot); };
        // Also runs inside the swap try blocks, including restoration after a refused load.
        if (sv::strict_enabled(fam)) {
            if (!g_swapping) strata::lanetrace::init_main();
            if (sv::strict_checkpoint() != 0) bail("strict check failed after model bind");
        }
    };

    // The facts of the model that INFO (at the start) and SWAPOK (after a swap) tell the front: the same pairs, so that the front reads both lines with one reader.
    // batch_slots: the slots of a batch request (0 = the family has one slot: BGEN is not used). slot_read=1: the core reads the slot form of GEN. stop_ids: the ends of a request (the eos and the eot row).
    auto model_pairs = [&]() {
        std::vector<std::pair<std::string, std::string> > kvp;
        const char* arch = strata_one_get_any(&of, "m.arch");
        kvp.push_back(std::make_pair(std::string("family"), std::string(arch != nullptr ? arch : "?")));
        kvp.push_back(std::make_pair(std::string("slots"), std::to_string(max_slots)));
        kvp.push_back(std::make_pair(std::string("chunk"), std::to_string(sc.chunk)));   // RULING-ILOOP-FINDINGS 3.2 item 7: the 2 pairs that the drivers check (the read chunk and the drafter kind)
        kvp.push_back(std::make_pair(std::string("drafting"), drafting));
        kvp.push_back(std::make_pair(std::string("batch_slots"), std::to_string(max_slots > 1 ? max_slots : 0)));
        kvp.push_back(std::make_pair(std::string("slot_read"), std::string("1")));
        std::string ids;
        for (size_t i = 0; i < sc.stop_ids.size(); ++i) ids += (i > 0 ? "," : "") + std::to_string(sc.stop_ids[i]);
        kvp.push_back(std::make_pair(std::string("stop_ids"), ids));
        for (const OptRow& o : kOptRows) {
            double d = 0.0;
            if (strata_one_get_any(&of, o.row) != nullptr && strata_one_fact_dbl(&of, o.row, &d)) kvp.push_back(std::make_pair(std::string(o.name), std::to_string((long long) d)));
        }
        return kvp;
    };

    // The check of a SWAP_MODEL line before the drain (no change of the loaded model): the paths, the keys, and the file read of the family (probe_file). A refusal costs no drain.
    begin_model = [&](const std::string& line, bool already_pending, std::string& err) -> bool {
        (void) already_pending;   // a second line while one waits: the newer one replaces the older one (the older one never runs)
        strata::one::proto::ParsedSwap ps;
        if (!strata::one::proto::parse_swap_cmd(line, ps, err)) return false;
        ModelSpec nx;
        nx.shards = ps.paths;
        nx.id = ps.id;
        nx.facts = boot.facts;
        std::string explicit_facts;
        nx.pair = boot.pair;
        for (size_t i = 0; i < ps.kv.size(); ++i) {
            if (ps.kv[i].first == "facts") {
                explicit_facts = ps.kv[i].second;
                struct stat st;
                if (explicit_facts.find('\0') != std::string::npos || ::stat(explicit_facts.c_str(), &st) != 0 || !S_ISREG(st.st_mode)) {
                    err = "bad_path " + explicit_facts;
                    return false;
                }
            } else if (ps.kv[i].first == "pair") nx.pair = ps.kv[i].second;
            else { err = "unknown key " + ps.kv[i].first; return false; }
        }
        for (size_t i = 0; i < nx.shards.size(); ++i)
            if (!is_file_or_dir(nx.shards[i])) { err = "bad_path " + nx.shards[i]; return false; }   // the format of the file is the check of the family: probe_file
        if (!is_file_or_dir(nx.facts)) { err = "bad_path " + nx.facts; return false; }
        if (!is_file_or_dir(nx.pair)) { err = "bad_path " + nx.pair; return false; }
        if (fam->probe_file != nullptr) {
            std::vector<const char*> v;
            for (size_t i = 0; i < nx.shards.size(); ++i) v.push_back(nx.shards[i].c_str());
            strata_one_facts pf;
            std::memset(&pf, 0, sizeof(pf));
            char w[256];
            w[0] = '\0';
            const int prc = fam->probe_file(fam, v.data(), (int) v.size(), &pf, w, sizeof w);
            if (prc != 0) { err = w[0] != '\0' ? w : "the family refused the file"; strata_one_facts_free(&pf); return false; }
            for (int i = 0; i < pf.n; ++i) nx.overrides.emplace_back(pf.a[i].k, pf.a[i].v);
            strata_one_facts_free(&pf);
        }
        if (!explicit_facts.empty()) {
            // Use the same flat model-file reader as load_three. Keep these rows with the probed model for rollback.
            strata_oc_facts rows = {};
            if (strata_oc_load_kv(&rows, explicit_facts.c_str(), "m.", "m.") <= 0) {
                strata_oc_facts_free(&rows);
                err = "bad facts " + explicit_facts;
                return false;
            }
            // A pack path identifies the model the family probed. Facts may repeat it but cannot redirect the load.
            if (const char* pack = strata_oc_get(&rows, "m.pack_dir")) {
                for (const auto& row : nx.overrides) {
                    if (row.first == "m.pack_dir" && row.second != pack) {
                        strata_oc_facts_free(&rows);
                        err = "facts m.pack_dir conflicts with probed pack";
                        return false;
                    }
                }
            }
            for (int i = 0; i < rows.n; ++i) nx.overrides.emplace_back(rows.a[i].k, rows.a[i].v);
            strata_oc_facts_free(&rows);
        }
        pending = nx;
        return true;
    };

    // The swap itself, at no active slot (Keep::idle calls it after it forgot the conversations): close the old model, load the new one; on a fault load the old one again.
    // When the old one does not load either, the keeper is set to "unloaded" (a request line gets ERR engine_unloaded until a SWAP_MODEL works).
    run_model = [&](double drain_ms, std::string& text) -> bool {
        struct Guard { ~Guard() { g_swapping = false; } } guard;
        g_swapping = true;
        ModelSpec nx = pending;
        const std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
        auto since = [](const std::chrono::steady_clock::time_point& t) { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count(); };
        const long long free_before = vram_free_mib();
        // F2: every load, including rollback, requires a clean close. A failed
        // resolve can leave STATE rows even when it never opened a reader.
        long long pin_mid_b, free_mid;
        std::string err;
        auto close_checked = [&]() {
            close_model();
            strata_one_state_reset();
            pin_mid_b = one_pin_total();
            free_mid = vram_free_mib();
            strata_ot_mem(free_mid, pin_mid_b / 1048576.0, 0, 0, 0, 0, 0);
            if (pin_mid_b == pin_start_b) return true;
            std::fprintf(stderr, "[one-main] swap: the pin ledger is %lld bytes after the close, it was %lld bytes at the start\n", pin_mid_b, pin_start_b);
            if (!err.empty()) err += " ";
            err += "pin_imbalance pin_start_b=" + std::to_string(pin_start_b) + " pin_mid_b=" + std::to_string(pin_mid_b);
            return false;
        };
        if (!close_checked()) {
            keep.set_unloaded(true);
            text = err + " rolled_back=0";
            return false;
        }
        const double free_ms = since(t0);
        const std::chrono::steady_clock::time_point t1 = std::chrono::steady_clock::now();
        try { resolve_model(nx); open_card(nx); wire_model(nx); }
        catch (const SwapFail& f) {
            err = f.why;
            bool back = close_checked();
            if (back) {
                try { resolve_model(cur); open_card(cur); wire_model(cur); }
                catch (const SwapFail& rollback) {
                    back = false;
                    err += " (the roll back failed: " + rollback.why + ")";
                    close_checked();
                }
            }
            keep.set_unloaded(!back);
            for (char& c : err) if (c == '\n' || c == '\r') c = ' ';
            text = err + " rolled_back=" + (back ? "1" : "0");
            return false;
        }
        const double load_ms = since(t1);
        cur = nx;
        const long long free_after = vram_free_mib();
        strata_one_state_group_via("swap");
        strata_one_state_num("swap", "vram_free_boot_mib", vram_boot_mib);
        strata_one_state_num("swap", "vmm_gran_b", (long long) strata::core::vmm_granularity());
        strata_one_state_num("swap", "vram_free_before_mib", free_before);
        strata_one_state_num("swap", "vram_free_mid_mib", free_mid);
        strata_one_state_num("swap", "vram_free_after_mib", free_after);
        strata_one_state_num("swap", "pin_start_b", pin_start_b);
        strata_one_state_num("swap", "pin_mid_b", pin_mid_b);
        strata_one_state_num("swap", "drain_ms", (long long) drain_ms);
        strata_one_state_num("swap", "free_ms", (long long) free_ms);
        strata_one_state_num("swap", "load_ms", (long long) load_ms);
        strata_one_state_emit(stderr);   // one STATE line for each swap: the front and the kit read the newest value of each key
        state_drop("swap");   // and none at the exit: the kit counts N records for N swaps
        text = "model=" + strata::one::proto::pct_encode(base_name(nx.shards[0]));   // the form of the input (%20): the name stays one word of the line
        if (!nx.id.empty()) text += " id=" + nx.id;
        text += " ctx=" + std::to_string(max_ctx);
        const std::vector<std::pair<std::string, std::string> > kvp = model_pairs();
        for (size_t i = 0; i < kvp.size(); ++i) text += " " + kvp[i].first + "=" + kvp[i].second;
        text += " drain_ms=" + std::to_string((long long) drain_ms) + " free_ms=" + std::to_string((long long) free_ms) + " load_ms=" + std::to_string((long long) load_ms);
        return true;
    };

    // Built-in drafters share this handler. Families with external drafters bind their own in serve_bind.
    core_begin_drafter = [&](const std::string& line, bool already_pending, std::string& err) -> bool {
        if (already_pending) { err = "busy: a swap is already pending"; return false; }
        strata::one::proto::ParsedSwap ps;
        if (!strata::one::proto::parse_swap_cmd(line, ps, err)) return false;
        if (ps.paths.size() != 1) { err = "bad_args: expected SWAP_DRAFTER <off|kind> [kind=<dkind>] [id=<tag>]"; return false; }
        const std::string& arg = ps.paths[0];
        std::string kind = arg;
        for (const auto& kv : ps.kv) {
            if (kv.first != "kind") { err = "unknown key " + kv.first; return false; }
            if (ps.kv.size() != 1 || kv.second.empty() || (arg != "on" && kv.second != arg)) {
                err = "unsupported_drafter: conflicting kind";
                return false;
            }
            kind = kv.second;
        }
        if (kind == "on") kind = draft.configured_kinds();
        if ((kind == "off" && arg != "off") || !draft.supports(kind)) {
            err = "unsupported_drafter: " + arg;
            return false;
        }
        want_draft_arg = kind;
        want_draft_id = ps.id;
        return true;
    };
    core_run_drafter = [&](double drain_ms, std::string& text) -> bool {
        if (!draft.supports(want_draft_arg)) {
            text = "unsupported_drafter: " + want_draft_arg;
            return false;
        }
        const std::string active = draft.select_kind(want_draft_arg, max_slots);
        if (active != want_draft_arg) {
            draft.select_kind(drafting, max_slots);
            text = "drafter selection failed";
            return false;
        }
        drafting = active;
        bind_read_queued(draft.has_lookup());
        cur.selected_drafter = want_draft_arg;
        cur.bound_drafter = drafting;
        publish_drafter(cur.selected_drafter.c_str());
        if (sv::strict_enabled(fam)) {
            if (sv::strict_checkpoint() != 0) bail("strict check failed after drafter swap");
        } else {
            strata_one_state_emit(stderr);
        }
        text = "drafter=" + drafting + " kind=" + drafting;
        if (!want_draft_id.empty()) text += " id=" + want_draft_id;
        text += " drain_ms=" + std::to_string((long long) drain_ms);
        return true;
    };

    // Set CUDA_MODULE_LOADING=EAGER (LAZY under volta-forever; caller/env value such as Inkling2 wins)
    // before vram_boot_mib and open_card() so registered cubins reserve VRAM upfront rather than mid-run.
    if (strata::core::apply_default_cuda_module_loading()) {
        std::fprintf(stderr, "[one-main] volta-forever detected: setting CUDA_MODULE_LOADING=LAZY\n");
    }
    // The start of the card side: the free card memory and the pinned memory before the first open (the swap rows of the STATE line compare against them).
    // A family whose caller loaded the model before this start (boot_set) gives the state of before that load (HS-3 fix 2, finding HS3-B1; HS-4 finding HS4-B1).
    vram_boot_mib = fam->boot_set != 0 ? fam->boot_free_mib : vram_free_mib();
    pin_start_b = fam->boot_set != 0 ? fam->boot_pin_b : (long long) one_pin_total();
    open_card(cur);

    // 9. the serve loop
    sv::Intake& in = sv::Intake::create_fd(0);   // fd 0, not the C++ input stream: the reader holds no stdin lock, so exit() does not wait for it
    // the hooks of S1 (the intake), S2 (the pass) and KEEP; the admit is the hook accept of the intake
    cmds.hooks.pre = [&keep](const std::string& l) { return keep.pre(l); };
    cmds.hooks.reuse = [&keep](sv::Req& r) { return keep.reuse(r); };
    cmds.hooks.started = [&keep](sv::Req& r, int u) { keep.started(r, u); };
    cmds.hooks.busy = [&keep]() { return keep.swap_pending(); };   // HS-1 finding F1: with a swap that waits, no wait for a line at no active slot; the swap runs in serve.hooks.idle (below)
    cmds.hooks.accept = [&e, &in, &keep, fam](sv::Req& r, std::string& err) {
        if (!keep.accept_keys(r, err)) return false;
        if (admit_room(e, r, &err) != 0) return false;
        if (fam->work != nullptr) { fam->work(fam, r.slot, 1, in.depth()); one_admit::work_tracker().set(r.slot, true); }
        return true;
    };
    step.hooks.ckpt_save = [&keep](sv::Req& r) { return keep.ckpt_save(r); };
    step.hooks.ckpt_save_inside = [&keep](sv::Req& r, int n) { return keep.ckpt_save_inside(r, n); };
    step.hooks.read_fed = [&keep](sv::Req& r, int fed, int n) { keep.read_fed(r, fed, n); };
    step.hooks.poisoned = [&keep](sv::Req& r) { keep.poisoned(r); };
    if (fam->work != nullptr) {
        step.hooks.req_ended = [fam, &in](sv::Req& r, const char*) {
            fam->work(fam, r.slot, 0, in.depth());
            one_admit::work_tracker().set(r.slot, false);
        };
        step.hooks.admit_end = [fam, &in](sv::Req& r) {
            fam->work(fam, r.slot, 0, in.depth());
            one_admit::work_tracker().set(r.slot, false);
        };
    }
    wire_model(cur);
    sv::Serve serve(slots, cmds, step, in);
    serve.hooks.plan = [&keep, &sched](sv::Slots& s, int& n, int& sole) { sched.plan(s, n, sole); keep.first_step(s, n, sole); sched.keep_k(s, n, sole); keep.first_step(s, n, sole); };   // the slice, the first step of the shared start (ink_serve.h:1090-1121), the K cap and the read-first pick (:1152-1237), the first step again (:1238: a no-op when the first one ran)
    serve.hooks.draft = draft.hook();
    serve.hooks.after_pass = draft.after_hook();   // together with the draft hook: a plain pass gives the drafters their tap rows
    serve.hooks.idle = [&keep, &cmds, &e, &R, &fam]() {
        const int act = keep.idle(cmds);
        if (act == sv::kIdleNone && e.pools.has_experts()) {   // no request runs: return freed chunks back to experts
            if (e.pools.on()) {
                strata::one::mem_shrink(e.mem, *e.pools.kv, e.pools.kv->mapped_chunks(), false);
                strata::one::mover::return_to_pool(*e.pools.experts, e.pools.mv, strata::one::mover::take_from_kv(*e.pools.experts, *e.pools.kv), false);
            } else if (!pool_hooks_family_holds(e, fam)) {   // review rank 17 item 3: while the family E2 is armed it promotes by its plan at the end of a request (on_reset); a blind promote here fills the card, and the next admit demotes again
                one_admit::AdmitIn pin;
                int64_t proom = 0;
                std::string pw;
                if (strata_one_dev_read(&pin, &proom, &pw) && pin.free_b > 0) {
                    const uint64_t keep_b = idle_keep_bytes(one_reserve_or(e.facts, 0.0), R[R_POOL_IDLE_KEEP_MIB]);   // review rank 17: the next admit keeps its room; no demote right after the promote
                    (void) strata::one::mover::promote_to_budget(*e.pools.experts, e.pools.mv, (uint64_t) pin.free_b, keep_b, 0, /*allow_os_alloc=*/true);
                }
            }
        }
        return act;
    };
    serve.hooks.at_end = [&keep](sv::Slots& s) { keep.at_end(s); };

    {
        std::vector<std::pair<std::string, std::string> > kvp = model_pairs();
        kvp.insert(kvp.begin(), std::make_pair(std::string("engine"), std::string("one")));
        sv::announce(stdout, kvp, max_ctx);
    }
    if (!sv::strict_enabled(fam)) strata::lanetrace::init_main();   // strict loads initialized before READY
    const int rc = serve.run();
    if (keep.unloaded()) {   // close_checked already released the model. Do not publish its exit counters.
        strata_ot_flush_exit();
        return rc;
    }
    if (e.paged) {   // the block table at the end of the run (the slots keep their blocks until a reset)
        strata_one_state_num("main", "kv_blocks", e.mem.blocks_in_use());
        strata_one_state_num("main", "kv_used_b", (long long) e.mem.used_bytes());
        strata_one_state_num("main", "kv_range_b", e.pools.kv != nullptr ? (long long) e.pools.kv->total_bytes() : 0);
        if (e.mem.cfg().prefix_on) {
            strata_one_state_num("main", "kv_kept", (long long) e.mem.kept_count());
            strata_one_state_num("main", "kv_adopted", (long long) e.mem.adopted_count());
            strata_one_state_num("main", "kv_cow_copies", (long long) e.mem.cow_copies());
            strata_one_state_num("main", "kv_img_b", (long long) imgs.total_bytes());
        }
    }
    if (step.req_faults > 0) strata_one_state_num("main", "req_faults", step.req_faults);   // U-FAULT-CORE: the requests that ended on a request fault (none = no number: the STATE line of today)
    if (R.present[R_SCHED_SER]) {   // U13: the group sched (no row = no group: the STATE line of the parent, byte for byte)
        strata_one_state_group_via("sched");
        strata_one_state_num("sched", "ser", sched.ser);
        strata_one_state_num("sched", "steps", sched.st.steps);
        strata_one_state_num("sched", "slices", sched.st.slices);
        strata_one_state_num("sched", "parked", sched.st.parked);
    }
    if (R.present[R_SCHED_KEEP]) {   // ID3 U-MAIN: the 3 numbers of SchedPlan::keep_k (no row = no number: the STATE line of today)
        strata_one_state_group_via("sched");
        strata_one_state_num("sched", "keep", sched.keep);
        strata_one_state_num("sched", "keep_cuts", sched.keep_cuts);
        strata_one_state_num("sched", "read_first", sched.read_first);
    }
    if (draft.on) {   // ID3 U-MAIN: the counts of the core drafter path (the proof of the path for the kit unit K-ID3)
        strata_one_state_group_via("draft");
        strata_one_state_num("draft", "fused_rounds", draft.fused_rounds);
        strata_one_state_num("draft", "forest_rounds", draft.forest_rounds);
        strata_one_state_num("draft", "offered", draft.offered);
        strata_one_state_num("draft", "accepted", draft.accepted);
        if (draft.depth_lowerings > 0) strata_one_state_num("draft", "depth_lowerings", draft.depth_lowerings);
    }
    strata_ot_flush_exit();   // TRACE-FIX F2: the records that no request end took (fatal step, QUIT in a request) go out before STATE; a family hub may have no atexit. Trace off or no record = no work
    strata_one_state_emit(stderr);
    dkv = DevKvCopy{};
    close_loaded();
    if (rd_open && rd.close != nullptr) rd.close(&rd);
    return rc;
}

#ifndef STRATA_ONE_NO_MAIN
int main(int argc, char** argv) { return strata_one_main(argc, argv); }
#endif
