#!/bin/bash
# SWAP-MAIN.sh - unit HS-2 (hot swap, the one main): host test of the swap in engine/src/one/one_main.cpp. ASD-STE100. Needs g++ and python3 only (no CUDA, no card, no box).
# Design: desk/qwen4/plan/rulings/HOTSWAP-DESIGN-F2-15dec.md section 4.3 row HS-2, as amended by HOTSWAP-F2-AMEND-15dec.md (B3, B4, B5, S3). Form: e2/MAIN.sh (the real one_main.cpp and a toy family in a wrapper).
# The toy family here has TWO models (the files A.bin and B.bin: key value lines of the facts that the family probe reads), room for ONE model on the card (a second open with the first one open is refused),
# the call probe_file, a count of the opens (TOYOPEN lines) and a write of one switch outside the resolver (STRATA_TOY_KEEP) at its first open.
# Cases (each one has a failure text with its name):
#   K1  --serve is accepted (the front spawns the program with it); the INFO line holds batch_slots, slot_read=1, stop_ids and the optional rows default_thinking, think_start, think_end, hold_tok.
#   K2  A -> B -> A through SWAP_MODEL with NO facts= on the line: the facts come from probe_file. After the swap to B the tokens of a greedy, a non-greedy (the default seed of B), a seeded and a hold request are
#       the tokens of a program that BOOTED on B (vocab, stop ids, seed, context), and after the way back the tokens of A. SWAPOK holds ctx, stop_ids, think_* and hold_tok of the new model.
#   K3  the context of B is the row of its pair file: a prompt of 130 tokens is refused with B and runs with A (Commands::max_ctx).
#   K4  the overlay: the switch of the resolver (a SET row on m.toy.width) is gone after the swap to B and back after the swap to A; the switch of another writer stays (strata_one_ov_clear and the keep list).
#   K5  the group swap of STATE: 10 keys, EXACTLY one line for each model swap (K5-EXACT: = N, the kit score.py wants N), none in the STATE line of the exit; vram_free_boot_mib, vmm_gran_b, before, mid (the card is free), after, pin_start_b, pin_mid_b.
#   K6  a refusal before the drain (bad path, probe_file refuses): SWAPERR, the model stays open (no TOYCLOSE) and serves.
#   K7  a swap that fails at the open: SWAPERR with rolled_back=1, the old model serves again with its tokens.
#   K8  a swap that fails and cannot roll back: SWAPERR rolled_back=0, a request gets ERR engine_unloaded, a good SWAP_MODEL loads again.
#   K9  a pack DIRECTORY is a good path of SWAP_MODEL.
#   K10 finding F1 in the main: GEN and SWAP_MODEL and then the end of the input (no more line): SWAPOK comes (Commands::hooks.busy and serve.hooks.idle are wired together).
#   K11 the slice of the serial plan: the counters of SchedPlan start again after a swap (all fields of SchedPlan are reset). The input is a file (TOY_SER=1 holds the first read until all lines are in the queue), not a fifo (HS-2-FLAKE-r0).
#   K12 the source: the rows of the model are read in ONE place (activate, used at the boot and at the swap); the calls that the log cannot show (draft.clear, Lane::drain, set_default_seed, req_ending).
#   K13 the data: DATA.SHA256 holds; the facts rows of the families (Qwen4, Inkling2: think rows and, since HS-3, the rows eos_token_id 200006 and eot_token_id 199999).
# The cases of the fix round 2 (review HS-2-REV-r0):
#   K14 B2: a swap that fails with a roll back that works (rolled_back=1) while the engine was unloaded: the old model is open and serves (the state unloaded follows the roll back).
#   K15 B3: a slot refusal during a swap: no ERR line on the wire before SWAPERR (the text goes to stderr); the start keeps the ERR line on stdout.
#   K16 S1: a bind call of the family that sets keep.swap.begin_model and run_model: the hooks of the engine are set after each bind call.
#   K17 S2: a model file name with a space or a percent sign stands in the percent form (%20, %25) in SWAPOK.
#   K18 S5: the default seed is the row of the open model: a request with no seed equals the request with seed=<the row> (the reference does not run the program under test).
# The cases of the fix round 3 (reviews HS-2-REV-r1, HS-3-r1 section 5, HS-4-REV-r0 finding HS4-B3):
#   K19 BOOT (HS3-B1, HS4-B1): a family that loaded the model before the core start gives boot_set, boot_free_mib and boot_pin_b (TOY_BOOT=1); the rows vram_free_boot_mib and pin_start_b of each swap are those values.
#   K20 CLOSE (HS4-B3, core part): a family that loads in spec (TOY_LOAD_IN_SPEC=1) gets ONE close for each load: after a refused pair=, after a failed roll back, after a fault at the start, and at QUIT.
#   K21 N2 (HS-2-REV-r1): the STATE line of the exit after 2 swaps holds the keys of the run with no swap (state_drop loses no other entry).
#   K22 N4 (HS-2-REV-r1): a roll back that fails INSIDE wire_model (TOY_BIND_FAIL=2), after the old model opened, closes that model.
#   K23 HSSTATE: a pin imbalance at close prevents both target and rollback loads. LM records the ledger even on refusal.
# ONE_MAIN_SRC (default src/one/one_main.cpp): the file under test (the mutation runs and the base run use it).
set -u
trap '' PIPE
D=$(cd "$(dirname "$0")" && pwd)
S=$(cd "$D/../../.." && pwd)            # the engine folder
SRC=${ONE_MAIN_SRC:-$S/src/one/one_main.cpp}
O=${TMPDIR:-/tmp}/swap_main_test.$$
mkdir -p "$O"; trap 'rm -rf "$O"' EXIT
F="-std=c++17 -Wall -Wextra -Werror -pthread"
NFAIL=0
fail() { echo "FAIL SWAP-MAIN: $*"; NFAIL=$((NFAIL + 1)); [ "${SWAP_MAIN_KEEP_GOING:-0}" = 1 ] || exit 1; }   # SWAP_MAIN_KEEP_GOING=1: the run goes on after a FAIL line and shows each case that fails (the base run, the mutation runs)
has() { case "$1" in *"$2"*) return 0;; esac; return 1; }
[ -f "$SRC" ] || fail "$SRC does not exist"

# 1 the build: the toy family of MAIN with the 3 symbols wrapped (the family file is test code that this unit does not change)
cat > "$O/toy_tu.cpp" <<'CPP'
#define strata_one_family toy_strata_one_family_base
#define strata_one_open_reader toy_open_reader_base
#define strata_one_dev_read toy_dev_read_base
#include "toy_family.hpp"
#undef strata_one_family
#undef strata_one_open_reader
#undef strata_one_dev_read
#include "core/one_huge.hpp"
#include <filesystem>
#include <fstream>
#include <sstream>
#include "strata/core/vmm.hpp"
namespace {
std::string g_path;          // the path of the last reader: a file, or a pack directory (its model.txt)
int g_opens = 0;
std::vector<int> g_fail;     // TOY_FAIL_OPENS: the numbers of the opens that fail
std::vector<int> g_fail_slot;   // TOY_FAIL_SLOTS: the numbers of the opens whose slot_open refuses (the open itself works)
typedef int (*open_fn)(strata_family*, const strata_reader*, char*, size_t);
typedef void (*close_fn)(strata_family*);
typedef int (*slot_fn)(strata_family*, int);
typedef const strata_fam_state* (*spec_fn)(strata_family*, int*);
open_fn g_base_open = nullptr;
close_fn g_base_close = nullptr;
slot_fn g_base_slot = nullptr;
spec_fn g_base_spec = nullptr;
// TOY_LOAD_IN_SPEC=1: the toy loads its model in spec, as DeepSeek does (ds4 ensure_loaded in cb_spec), before open runs. TOYLOAD n = a load; TOYCLOSE = a close that freed a model; TOYCLOSE0 = a close that did nothing
// (the close is idempotent, so a second call to it is not an error: the test counts it, because the core must call close ONE time for each spec). With the switch unset the toy is as before: a close that frees nothing is silent.
bool g_spec_load = false;
bool g_loaded = false;       // a model of a spec call stands on the card
int g_loads = 0;
int g_bind_calls = 0, g_bind_fail = 0;   // TOY_BIND_FAIL=n: the call n of serve_bind refuses (the swap fails inside wire_model, after the open worked)
bool slurp(const std::string& p, std::string* out) {
    std::error_code ec;
    std::string f = std::filesystem::is_directory(p, ec) ? p + "/model.txt" : p;
    std::ifstream in(f);
    if (!in) return false;
    std::stringstream ss;
    ss << in.rdbuf();
    *out = ss.str();
    return true;
}
std::string base_name(const std::string& p) { const size_t k = p.find_last_of('/'); return k == std::string::npos ? p : p.substr(k + 1); }
int w_accepts(strata_family* f, const strata_one_facts* rows, char* why, size_t nwhy) {
    if (strata_one_get(rows, "m.expert_bytes"))
        std::printf("TOYFACT %lld %lld %lld %lld\n", strata_one_fact_num(rows, "m.vocab", 0), strata_one_fact_num(rows, "m.hidden_size", 0),
                    strata_one_fact_num(rows, "m.num_experts_per_tok", 0), strata_one_fact_num(rows, "m.expert_bytes", 0));
    if (const char* pack = strata_one_get(rows, "m.pack_dir")) std::printf("TOYPACK %s\n", pack);
    return toy::accepts(f, rows, why, nwhy);
}
int w_open(strata_family* f, const strata_reader* file, char* why, size_t nwhy) {
    toy::Fam* g = static_cast<toy::Fam*>(f->self);
    ++g_opens;
    for (int n : g_fail) if (n == g_opens) { std::snprintf(why, nwhy, "toy open refused #%d", g_opens); return -1; }
    if (g->opened) { std::snprintf(why, nwhy, "toy card is full: a model is open"); return -1; }   // the card holds ONE model
    const int rc = g_base_open(f, file, why, nwhy);
    if (rc != 0) return rc;
    std::string txt;
    int V = 16;
    if (slurp(g_path, &txt)) { const size_t k = txt.find("m.vocab "); if (k != std::string::npos) V = std::atoi(txt.c_str() + k + 8); }
    g->V = V;
    g->W = V;
    if (g_opens == 1) strata_one_ov_set("STRATA_TOY_KEEP", "k");   // a writer of the overlay that is not the resolver
    const char* sw = strata_one_env("STRATA_TOY_SWITCH");
    const char* kp = strata_one_env("STRATA_TOY_KEEP");
    std::printf("TOYOPEN %d %s sw=%s keep=%s\n", g_opens, base_name(g_path).c_str(), sw != nullptr ? sw : "-", kp != nullptr ? kp : "-");
    std::fflush(stdout);
    return 0;
}
void w_close(strata_family* f) {
    const bool held = static_cast<toy::Fam*>(f->self)->opened != 0 || g_loaded;
    if (held) std::printf("TOYCLOSE\n"); else if (g_spec_load) std::printf("TOYCLOSE0\n");
    std::fflush(stdout);
    g_loaded = false;
    g_base_close(f);
    // Book a runtime pin at a chosen close. K19 restores the pre-load baseline, K23 leaks above it.
    const char* pin = std::getenv("TOY_PIN_CLOSE");
    if (held && pin && g_opens == std::atoi(pin)) {
        one_huge_cap_set_gb(1);
        if (!one_pin_reserve("toy", 4096)) std::abort();
    }
}
const strata_fam_state* w_spec(strata_family* f, int* n) {
    if (g_spec_load && !g_loaded) {   // the first spec call after a close loads; the later calls (keep.init, refresh_spec) find the model loaded, as ensure_loaded of ds4 does
        g_loaded = true;
        std::printf("TOYLOAD %d\n", ++g_loads);
        std::fflush(stdout);
    }
    return g_base_spec(f, n);
}
int w_bind_fail(strata_family*, void*, void*, char* why, size_t nwhy) {
    if (++g_bind_calls != g_bind_fail) return 0;
    std::snprintf(why, nwhy, "toy refuses the bind #%d", g_bind_calls);
    return -1;
}
int w_slot_open(strata_family* f, int s) { for (int n : g_fail_slot) if (n == g_opens) return -1; return g_base_slot(f, s); }
// TOY_HIJACK=1: the bind call of the family sets the swap hooks of the model to its own (the form of ink_one_seam.h:517-520 before HS-3). The engine must set its hooks AFTER each bind call.
int w_bind(strata_family*, void* keep, void*, char*, size_t) {
    strata::one::serve::Keep* k = static_cast<strata::one::serve::Keep*>(keep);
    k->swap.begin_model = [](const std::string&, bool, std::string& err) { err = "toy family hook: the swap of the model is not the swap of the engine"; return false; };
    k->swap.run_model = [](double, std::string& text) { text = "toy family hook"; return false; };
    return 0;
}
int w_probe(strata_family*, const char* const* shards, int n, strata_one_facts* out, char* why, size_t nwhy) {
    std::string txt;
    if (n < 1 || !slurp(shards[0], &txt)) { std::snprintf(why, nwhy, "toy cannot read the file"); return -1; }
    if (txt.find("REFUSE_PROBE") != std::string::npos) { std::snprintf(why, nwhy, "toy probe refuses this file"); return -1; }
    std::istringstream ls(txt);
    std::string line;
    while (std::getline(ls, line)) {
        const size_t sp = line.find(' ');
        if (sp != std::string::npos) strata_one_set(out, line.substr(0, sp).c_str(), line.substr(sp + 1).c_str());
    }
    return 0;
}
}  // namespace
strata_family* strata_one_family(void) {
    strata_family* f = toy_strata_one_family_base();
    if (const char* fo = std::getenv("TOY_FAIL_OPENS")) { std::istringstream is(fo); std::string t; while (std::getline(is, t, ',')) if (!t.empty()) g_fail.push_back(std::atoi(t.c_str())); }
    if (const char* fs = std::getenv("TOY_FAIL_SLOTS")) { std::istringstream is(fs); std::string t; while (std::getline(is, t, ',')) if (!t.empty()) g_fail_slot.push_back(std::atoi(t.c_str())); }
    g_base_open = f->open; g_base_close = f->close; g_base_slot = f->slot_open; g_base_spec = f->spec;
    f->open = w_open; f->close = w_close; f->slot_open = w_slot_open; f->spec = w_spec;
    f->probe_file = w_probe;
    if (std::getenv("TOY_SAVE")) f->kv_pos_bytes = nullptr;
    f->accepts = w_accepts;
    if (std::getenv("TOY_BOOT_FACTS")) {
        static strata_one_facts boot = {};
        strata_one_set(&boot, "m.hidden_size", "16");
        strata_one_set(&boot, "m.num_experts_per_tok", "2");
        strata_one_set(&boot, "m.expert_bytes", "2048");
        f->boot_facts = &boot;
    }
    g_spec_load = std::getenv("TOY_LOAD_IN_SPEC") != nullptr;
    if (std::getenv("TOY_HIJACK") != nullptr) f->serve_bind = w_bind;
    if (const char* bf = std::getenv("TOY_BIND_FAIL")) { g_bind_fail = std::atoi(bf); f->serve_bind = w_bind_fail; }
    if (std::getenv("TOY_BOOT") != nullptr) { f->boot_set = 1; f->boot_free_mib = 12345; f->boot_pin_b = 4096; }   // the card state of before a load that a caller did before the core start (the card reads 15000 MiB free and no pin)
    return f;
}
int strata_one_open_reader(const std::vector<std::string>& shards, strata_reader* out, std::string* why) { g_path = shards.empty() ? "" : shards[0]; return toy_open_reader_base(shards, out, why); }
// The card: 15000 MiB free with no model, 1000 MiB with one model open (the cap of one model).
bool strata_one_dev_read(one_admit::AdmitIn* in, int64_t* room, std::string* why) {
    const bool ok = toy_dev_read_base(in, room, why);
    const int64_t MiB = 1048576;
    in->free_b = (toy::fam().opened ? 1000 : 15000) * MiB;
    return ok;
}
namespace strata::core {
bool vmm_available() { return false; }
uint64_t vmm_granularity() { return 2097152; }
VmmChunk vmm_chunk_new() { return 0; }
void vmm_chunk_free(VmmChunk) {}
bool vmm_copy_d2d(void*, const void*, uint64_t) { return false; }
bool VmmRange::reserve(uint64_t) { return false; }
void VmmRange::release() {}
VmmChunk VmmRange::unmap(int64_t) { return 0; }
bool VmmRange::map_one(int64_t, VmmChunk) { return false; }
bool VmmRange::commit_run(int64_t, int64_t) { return false; }
}  // namespace strata::core
CPP
g++ $F -I "$S/src/one" -I "$S/src" -I "$S/include" -I "$D" "$SRC" "$O/toy_tu.cpp" -o "$O/one_swap" 2> "$O/build.err" || fail "the build of one_main with the 2-model toy family: $(head -c 600 "$O/build.err")"
BIN="$O/one_swap"

# 2 the data folders: one for each model (profile, pc, pair, facts of the boot, the model file M.bin)
mk() {   # $1 folder; $2 vocab; $3 eos; $4 eot ("" none); $5 seed; $6 max_ctx; $7 toy.width; $8 "think" = the 4 think rows in the model file and in the facts
    local d=$1
    mkdir -p "$d"
    printf 'FORM|one-profile-1\nFAMILY|dense|m.num_hidden_layers>0\nSET|STRATA_TOY_SWITCH|1|m.toy.width>2|the switch of the resolver\n' > "$d/profile.txt"
    printf 'pc.gpu.vram_mib 16000\ngpu.alloc_gran_mib 8\ngpu.reserve_boot_mib 64\n' > "$d/pc.txt"
    printf 'reserve.base_mib 88\nreserve.slot_mib 160\nreserve.graph_cap_slots 2\nreserve.ctx_base_tok 32768\nreserve.ctx_step_mib 0\nreserve.swap_guard_mib 16\nmax_slots 2\nserve.max_ctx %s\nserve.seed %s\nkv.align_tokens 16\nkv_fmt_min_ctx 100000\nkeep.max_defer 8\n' "$6" "$5" > "$d/pair.txt"
    printf 'pair.serve.top_k_cap 128\npair.serve.finite_stride 67\npair.serve.loop_min_len 96\npair.serve.loop_max_period 32\npair.serve.loop_short_period 4\npair.serve.loop_short_reps 24\npair.serve.loop_long_reps 10\npair.serve.top_k_default 64\npair.serve.last_n_default 64\n' >> "$d/pair.txt"
    printf 'arch toy\nnum_hidden_layers 4\nhidden_size 8\nvocab %s\neos_token_id %s\ntoy.width %s\nreserve.m_forest_cap 8\nreserve.t1_stage_mib 33\nreserve.kv_move_visit_kb 3.0\nreserve.drafter_slot_mib 0\nreserve.drafter_kv_step_mib 0\n' "$2" "$3" "$7" > "$d/facts.txt"
    printf 'm.vocab %s\nm.eos_token_id %s\nm.toy.width %s\n' "$2" "$3" "$7" > "$d/M.bin"
    if [ -n "$4" ]; then echo "eot_token_id $4" >> "$d/facts.txt"; echo "m.eot_token_id $4" >> "$d/M.bin"; fi
    if [ "$8" = think ]; then
        printf 'default_thinking 1\nthink_start_token_id 5\nthink_end_token_id 6\nhold_token_id 6\n' >> "$d/facts.txt"
        printf 'm.default_thinking 1\nm.think_start_token_id 5\nm.think_end_token_id 6\nm.hold_token_id 6\n' >> "$d/M.bin"
    fi
}
mk "$O/A" 16 9 "" 42 256 3 ""
mk "$O/B" 20 11 12 77 128 1 think
echo "pair.serve.read_slot_rows 8" >> "$O/B/pair.txt"   # B-only STATE entry
mkdir -p "$O/pack"; cp "$O/B/M.bin" "$O/pack/model.txt"
printf 'm.vocab 20\nREFUSE_PROBE\n' > "$O/bad.bin"

# the driver: a fifo to the engine; a line ">text" is sent, a line "?pattern n" waits until n lines of the output match
drive() {   # $1 folder (the boot model: its M.bin); $2 script file; the rest = extra arguments of the engine. Sets RC, OUT, ERR.
    local dir=$1 scr=$2; shift 2
    local fifo="$dir/in.fifo"
    rm -f "$fifo" "$dir/rc.txt"; mkfifo "$fifo"; : > "$dir/out.txt"; : > "$dir/err.txt"
    ( env -i ${TOY_BOOT_FACTS:+TOY_BOOT_FACTS=$TOY_BOOT_FACTS} STRATA_ONE_PROFILE="$dir/profile.txt" STRATA_ONE_PC="$dir/pc.txt" STRATA_ONE_PAIR="$dir/pair.txt" ${TOY_FAIL_OPENS:+TOY_FAIL_OPENS=$TOY_FAIL_OPENS} ${TOY_FAIL_SLOTS:+TOY_FAIL_SLOTS=$TOY_FAIL_SLOTS} ${TOY_HIJACK:+TOY_HIJACK=$TOY_HIJACK} ${TOY_SER:+TOY_SER=$TOY_SER} ${TOY_WORK:+TOY_WORK=$TOY_WORK} ${TOY_BOOT:+TOY_BOOT=$TOY_BOOT} ${TOY_PIN_CLOSE:+TOY_PIN_CLOSE=$TOY_PIN_CLOSE} ${TOY_TRACE:+STRATA_ONE_TRACE=$TOY_TRACE} ${TOY_LOAD_IN_SPEC:+TOY_LOAD_IN_SPEC=$TOY_LOAD_IN_SPEC} ${TOY_BIND_FAIL:+TOY_BIND_FAIL=$TOY_BIND_FAIL} \
        ${TOY_PARK:+TOY_SAVE=1 STRATA_ONE_PFX_DISK=$TOY_PARK} \
        timeout 60 "$BIN" --serve --model "$dir/M.bin" --model-facts "$dir/facts.txt" "$@" < "$fifo" > "$dir/out.txt" 2> "$dir/err.txt"; echo $? > "$dir/rc.txt" ) &
    local pid=$!
    exec 7> "$fifo"
    local l w pat n k
    while IFS= read -r l; do
        case "$l" in
            '>'*) printf '%s\n' "${l#>}" >&7 ;;
            '?'*) w=${l#\?}; pat=${w% *}; n=${w##* }; k=0
                  until [ "$(grep -c -- "$pat" "$dir/out.txt")" -ge "$n" ] || [ $k -ge 300 ]; do sleep 0.05; k=$((k + 1)); done ;;
        esac
    done < "$scr"
    exec 7>&-
    wait $pid
    RC=$(cat "$dir/rc.txt" 2> /dev/null || echo 99); OUT=$(cat "$dir/out.txt"); ERR=$(cat "$dir/err.txt")
}
DONE_MASK='s/^\(DONE [0-9]* [0-9]*\) [0-9.]* [0-9.]* \([a-z]*\) .*/\1 \2/'   # DONE <n> <n> <time> <time> <reason> ...: the times are cut
proto() { printf '%s\n' "$1" | grep '^T \|^BT \|^DONE\|^BDONE\|^ERR' | sed "$DONE_MASK"; }
segment() {   # $1 = OUT; $2 = the number of the segment (0 = before the first SWAPOK or SWAPERR line); the protocol lines of that segment
    printf '%s\n' "$1" | awk -v want="$2" 'BEGIN{s=0} /^SWAPOK |^SWAPERR /{s++; next} s==want' | grep '^T \|^BT \|^DONE\|^BDONE\|^ERR' | sed "$DONE_MASK"
}
IDS130=$(printf '3,%.0s' $(seq 1 130)); IDS130=${IDS130%,}
reqs() {   # the 5 requests of one phase, each one waits for its DONE; $1 = the DONE count before the phase
    local k=$1
    printf '>GEN 30 3\n?^DONE %d\n' $((k + 1))
    printf '>GEN 8 temperature=1.5 2\n?^DONE %d\n' $((k + 2))
    printf '>GEN 8 temperature=1.5 seed=5 2\n?^DONE %d\n' $((k + 3))
    printf '>GEN 8 temperature=3 3\n?^DONE %d\n' $((k + 4))      # more requests with the default seed: the seed of the model must decide at least one of them
    printf '>GEN 8 temperature=3 5\n?^DONE %d\n' $((k + 5))
}

# K1 --serve and the INFO line
printf '>QUIT\n' > "$O/q.scr"
drive "$O/A" "$O/q.scr"
[ "$RC" = 0 ] || fail "K1: the run with --serve exit $RC: $OUT $ERR"
[ "$(printf '%s\n' "$OUT" | grep '^INFO ')" = "INFO engine=one family=toy slots=2 chunk=8 drafting=off batch_slots=2 slot_read=1 stop_ids=9" ] || fail "K1: the INFO line of A: $(printf '%s\n' "$OUT" | grep '^INFO ')"
drive "$O/B" "$O/q.scr"
[ "$(printf '%s\n' "$OUT" | grep '^INFO ')" = "INFO engine=one family=toy slots=2 chunk=8 drafting=off batch_slots=2 slot_read=1 stop_ids=11,12 default_thinking=1 think_start=5 think_end=6 hold_tok=6" ] || fail "K1: the INFO line of B (2 stop ids and the rows of the thinking): $(printf '%s\n' "$OUT" | grep '^INFO ')"

# the references: a program that BOOTS on A and a program that BOOTS on B run the 5 requests of a phase
reqs 0 > "$O/ref.body"; { cat "$O/ref.body"; printf '>QUIT\n'; } > "$O/ref.scr"
statekeys() { printf '%s\n' "$1" | grep '^\[one-core\] STATE' | tail -1 | grep -o '"[A-Za-z0-9_.]*":' | tr -d '\n'; }   # the names of the keys of the STATE line of the exit, in order (the values change with the run)
drive "$O/A" "$O/ref.scr"; [ "$RC" = 0 ] || fail "K2: the reference run on A exit $RC: $OUT $ERR"; REF_A=$(proto "$OUT"); REF_KEYS=$(statekeys "$ERR")
drive "$O/B" "$O/ref.scr"; [ "$RC" = 0 ] || fail "K2: the reference run on B exit $RC: $OUT $ERR"; REF_B=$(proto "$OUT")
[ "$(printf '%s\n' "$REF_A" | grep -c '^DONE')" = 5 ] && [ "$(printf '%s\n' "$REF_B" | grep -c '^DONE')" = 5 ] || fail "K2: a reference run gave no 5 DONE lines: [$REF_A] [$REF_B]"
[ "$REF_A" != "$REF_B" ] || fail "K2: the 2 models give the same tokens: the test cannot see a stale model"

# K2 K3 K4 K5: A -> B -> A with the 4 requests of each phase
{ reqs 0
  printf '>SWAP_MODEL %s pair=%s id=b\n?^SWAPOK 1\n' "$O/B/M.bin" "$O/B/pair.txt"
  reqs 5
  printf '>GEN 2 %s\n?^ERR 1\n' "$IDS130"
  printf '>SWAP_MODEL %s\n?^SWAPOK 2\n' "$O/A/M.bin"
  reqs 10
  printf '>GEN 2 %s\n?^DONE 16\n' "$IDS130"
  printf '>QUIT\n'; } > "$O/ab.scr"
drive "$O/A" "$O/ab.scr"
[ "$RC" = 0 ] || fail "K2: the swap run exit $RC: $OUT $ERR"
[ "$(printf '%s\n' "$OUT" | grep -c '^SWAPOK')" = 2 ] || fail "K2: 2 SWAPOK lines expected: $OUT"
has "$OUT" "SWAPERR" && fail "K2: a SWAPERR line in the swap run: $OUT"
[ "$(segment "$OUT" 0 | head -$(printf '%s\n' "$REF_A" | wc -l))" = "$REF_A" ] || fail "K2: the tokens of A before the swap differ from the run that boots on A: [$(segment "$OUT" 0)] against [$REF_A] out: $(printf '%s\n' "$OUT" | head -12 | tr '\n' '|')"
SEG1=$(segment "$OUT" 1)
[ "$(printf '%s\n' "$SEG1" | head -$(printf '%s\n' "$REF_B" | wc -l))" = "$REF_B" ] || fail "K2: after the swap to B the tokens differ from the run that BOOTS on B (stale vocab, stop ids, seed or hold?): [$(printf '%s\n' "$SEG1" | head -$(printf '%s\n' "$REF_B" | wc -l))] against [$REF_B]"
SEG2=$(segment "$OUT" 2)
[ "$(printf '%s\n' "$SEG2" | head -$(printf '%s\n' "$REF_A" | wc -l))" = "$REF_A" ] || fail "K2: after the way back to A the tokens differ from the run that boots on A: [$(printf '%s\n' "$SEG2" | head -$(printf '%s\n' "$REF_A" | wc -l))] against [$REF_A]"
SOK1=$(printf '%s\n' "$OUT" | grep '^SWAPOK' | sed -n 1p); SOK2=$(printf '%s\n' "$OUT" | grep '^SWAPOK' | sed -n 2p)
for kv in "ctx=128" "stop_ids=11,12" "batch_slots=2" "slot_read=1" "default_thinking=1" "think_start=5" "think_end=6" "hold_tok=6" "M.bin"; do has "$SOK1" "$kv" || fail "K2: the SWAPOK line of B lacks $kv: $SOK1"; done
for kv in "ctx=256" "stop_ids=9" "batch_slots=2"; do has "$SOK2" "$kv" || fail "K2: the SWAPOK line of A lacks $kv: $SOK2"; done
for kv in "default_thinking" "think_end" "hold_tok" "stop_ids=11"; do if has "$SOK2" "$kv"; then fail "K2: the SWAPOK line of A holds a fact of B ($kv): $SOK2"; fi; done
# K3 the context of B
has "$(segment "$OUT" 1)" "ERR prompt length out of range (1..127)" || fail "K3: B (max_ctx 128) must refuse a prompt of 130 tokens: $(segment "$OUT" 1 | tail -3)"
[ "$(segment "$OUT" 2 | tail -1 | cut -c1-5)" = "DONE " ] || fail "K3: A (max_ctx 256) must run a prompt of 130 tokens: $(segment "$OUT" 2 | tail -3)"
# K4 the overlay
[ "$(printf '%s\n' "$OUT" | grep '^TOYOPEN' | tr '\n' ';')" = "TOYOPEN 1 M.bin sw=1 keep=k;TOYOPEN 2 M.bin sw=- keep=k;TOYOPEN 3 M.bin sw=1 keep=k;" ] || fail "K4: the overlay at each open must be sw=1 keep=k, sw=- keep=k, sw=1 keep=k (the switch of the resolver goes with the model, the switch of another writer stays): $(printf '%s\n' "$OUT" | grep '^TOYOPEN' | tr '\n' ';')"
# K5 the group swap of STATE: one STATE line for each swap
SW=$(printf '%s\n' "$ERR" | grep '^\[one-core\] STATE' | grep -o '"swap":{[^}]*}')
[ "$(printf '%s\n' "$SW" | grep -c .)" = 2 ] || fail "K5-EXACT: the engine must write EXACTLY one STATE line with the group swap for each model swap (2 swaps, the kit wants N records): [$SW] in $(printf '%s\n' "$ERR" | grep -c 'STATE') STATE lines"
has "$(printf '%s\n' "$ERR" | grep '^\[one-core\] STATE' | tail -1)" '"swap"' && fail "K5-EXACT: the STATE line of the exit must hold no group swap: $(printf '%s\n' "$ERR" | grep '^\[one-core\] STATE' | tail -1 | cut -c1-300)"
# K21 finding N2 of the review HS-2-REV-r1: the drop of the group swap keeps every other entry. The STATE line of the exit after 2 swaps holds the same keys, in the same order, as the STATE line of the exit of the run with no swap
# (REF_KEYS): a drop that loses the first entry of the table (a loop that starts at 1) or any other entry changes the list, and K5-EXACT does not see it (it looks for the group swap only).
[ -n "$REF_KEYS" ] && [ "$(statekeys "$ERR")" = "$REF_KEYS" ] || fail "K21-N2: the STATE line of the exit after 2 swaps must hold the keys of the run with no swap, in the same order: [$(statekeys "$ERR")] against [$REF_KEYS]"
has "$(printf '%s\n' "$ERR" | grep '^\[one-core\] STATE' | grep '"swap"' | head -1)" '"read_slot_rows":"8"' || fail "K21: B must publish its optional read_slot_rows"
has "$ERR" '"read_slot_rows"' && [ "$(printf '%s\n' "$ERR" | grep -c 'read_slot_rows')" = 1 ] || fail "K21: B-only read_slot_rows survived the swap back to A"
SW1=$(printf '%s\n' "$SW" | sed -n 1p)
for kv in '"vram_free_boot_mib":"15000"' '"vmm_gran_b":"2097152"' '"vram_free_before_mib":"1000"' '"vram_free_mid_mib":"15000"' '"vram_free_after_mib":"1000"' '"pin_start_b":"0"' '"pin_mid_b":"0"'; do has "$SW1" "$kv" || fail "K5: the group swap lacks $kv: $SW1"; done
for key in drain_ms free_ms load_ms; do has "$SW1" "\"$key\":\"" || fail "K5: the group swap lacks the key $key: $SW1"; done

# K6 a refusal before the drain: the model stays open
{ printf '>SWAP_MODEL /nonexistent/x.bin\n?^SWAPERR 1\n'
  printf '>SWAP_MODEL %s\n?^SWAPERR 2\n' "$O/bad.bin"
  printf '>SWAP_MODEL --model\n?^SWAPERR 3\n'
  printf '>GEN 30 3\n?^DONE 1\n>QUIT\n'; } > "$O/ref6.scr"
drive "$O/A" "$O/ref6.scr"
[ "$RC" = 0 ] || fail "K6: exit $RC: $OUT $ERR"
[ "$(printf '%s\n' "$OUT" | grep -c '^SWAPERR')" = 3 ] || fail "K6: 3 SWAPERR lines expected: $OUT"
has "$OUT" "SWAPERR bad_path" || fail "K6: a path that does not exist must give SWAPERR bad_path: $OUT"
has "$OUT" "toy probe refuses this file" || fail "K6: the refusal of probe_file must be in the SWAPERR line: $OUT"
[ "$(printf '%s\n' "$OUT" | grep -c '^TOYCLOSE')" = 1 ] && [ "$(printf '%s\n' "$OUT" | grep -c '^TOYOPEN')" = 1 ] || fail "K6: a refusal before the drain must not close or open the model (one close at the end of the run only): $OUT"
FIRST_A=$(printf '%s\n' "$REF_A" | head -$(printf '%s\n' "$REF_A" | grep -n '^DONE' | head -1 | cut -d: -f1))
[ "$(proto "$OUT")" = "$FIRST_A" ] || fail "K6: the model does not serve after the refusals: [$(proto "$OUT")] against [$FIRST_A]"

# K7 a swap that fails at the open (the open 2 fails): rolled back, the old model serves again
{ printf '>SWAP_MODEL %s pair=%s\n?^SWAPERR 1\n' "$O/B/M.bin" "$O/B/pair.txt"
  reqs 0
  printf '>QUIT\n'; } > "$O/k7.scr"
TOY_FAIL_OPENS=2 drive "$O/A" "$O/k7.scr"
[ "$RC" = 0 ] || fail "K7: exit $RC: $OUT $ERR"
has "$ERR" '"read_slot_rows"' && fail "K7: failed B state survived rollback to A"
has "$OUT" "rolled_back=1" || fail "K7: the SWAPERR line must say rolled_back=1: $OUT"
[ "$(printf '%s\n' "$OUT" | grep -c '^TOYOPEN')" = 2 ] || fail "K7: the boot open and the open of the roll back (open 3) expected: $(printf '%s\n' "$OUT" | grep '^TOYOPEN')"
[ "$(segment "$OUT" 1 | head -$(printf '%s\n' "$REF_A" | wc -l))" = "$REF_A" ] || fail "K7: after the roll back the tokens must be the tokens of A: $(segment "$OUT" 1)"
# K8 a swap that fails and cannot roll back (the opens 2 and 3 fail): no model; a good swap loads again
{ printf '>SWAP_MODEL %s pair=%s\n?^SWAPERR 1\n' "$O/B/M.bin" "$O/B/pair.txt"
  printf '>GEN 30 3\n?^ERR 1\n'
  printf '>SWAP_MODEL %s pair=%s\n?^SWAPOK 1\n' "$O/B/M.bin" "$O/B/pair.txt"
  printf '>GEN 30 3\n?^DONE 1\n>QUIT\n'; } > "$O/k8.scr"
TOY_FAIL_OPENS=2,3 drive "$O/A" "$O/k8.scr"
[ "$RC" = 0 ] || fail "K8: exit $RC: $OUT $ERR"
has "$OUT" "rolled_back=0" || fail "K8: the SWAPERR line must say rolled_back=0: $OUT"
has "$OUT" "ERR engine_unloaded" || fail "K8: a request with no model must give ERR engine_unloaded: $OUT"
has "$OUT" "SWAPOK" || fail "K8: a good SWAP_MODEL must load a model again: $OUT"
[ "$(printf '%s\n' "$OUT" | grep '^T ' | tr '\n' ';')" = "$(printf '%s\n' "$REF_B" | head -$(printf '%s\n' "$REF_B" | grep -n '^DONE' | head -1 | cut -d: -f1) | grep '^T ' | tr '\n' ';')" ] || fail "K8: after the way back the model B must give its tokens: $(proto "$OUT")"

# K9 a pack directory
{ printf '>SWAP_MODEL %s pair=%s\n?^SWAPOK 1\n' "$O/pack" "$O/B/pair.txt"
  printf '>GEN 30 3\n?^DONE 1\n>QUIT\n'; } > "$O/k9.scr"
drive "$O/A" "$O/k9.scr"
[ "$RC" = 0 ] || fail "K9: exit $RC: $OUT $ERR"
has "$OUT" "stop_ids=11,12" || fail "K9: a pack directory must be a good path of SWAP_MODEL: $OUT"
[ "$(segment "$OUT" 1 | head -$(printf '%s\n' "$REF_B" | grep -n '^DONE' | head -1 | cut -d: -f1))" = "$(printf '%s\n' "$REF_B" | head -$(printf '%s\n' "$REF_B" | grep -n '^DONE' | head -1 | cut -d: -f1))" ] || fail "K9: the tokens after the swap to the pack differ from B: $(segment "$OUT" 1)"

# K10 finding F1 in the main: GEN, SWAP_MODEL, then the end of the input. TOY_WORK=2 holds the first read until both lines are in the queue: the swap line comes while the GEN runs.
printf 'GEN 30 3\nSWAP_MODEL %s pair=%s\n' "$O/B/M.bin" "$O/B/pair.txt" > "$O/k10.in"
RC=0; env -i STRATA_ONE_PROFILE="$O/A/profile.txt" STRATA_ONE_PC="$O/A/pc.txt" STRATA_ONE_PAIR="$O/A/pair.txt" TOY_WORK=2 timeout 20 "$BIN" --model "$O/A/M.bin" --model-facts "$O/A/facts.txt" < "$O/k10.in" > "$O/k10.out" 2> "$O/k10.err" || RC=$?
[ "$RC" = 0 ] || fail "K10: exit $RC: $(cat "$O/k10.out") $(cat "$O/k10.err")"
grep -q '^SWAPOK' "$O/k10.out" || fail "K10: GEN, SWAP_MODEL and the end of the input must give SWAPOK (hooks.busy with serve.hooks.idle): $(cat "$O/k10.out")"
if grep -q '^SWAPERR' "$O/k10.out"; then fail "K10: SWAPERR in the F1 run: $(cat "$O/k10.out")"; fi

# K10-ID: queue both malformed swaps behind GEN. Both must fail before the active request finishes.
printf 'GEN 30 3\nSWAP_MODEL %s pair=%s id=\nSWAP_DRAFTER off id=a\tb\n' "$O/B/M.bin" "$O/B/pair.txt" > "$O/k10-id.in"
env -i STRATA_ONE_PROFILE="$O/A/profile.txt" STRATA_ONE_PC="$O/A/pc.txt" STRATA_ONE_PAIR="$O/A/pair.txt" TOY_WORK=2 timeout 20 "$BIN" --model "$O/A/M.bin" --model-facts "$O/A/facts.txt" < "$O/k10-id.in" > "$O/k10-id.out" 2> "$O/k10-id.err" || fail "K10-ID: $(cat "$O/k10-id.err")"
awk '/^SWAPERR bad_args: bad id$/ && !done {bad++; next} /^(SWAP|ERR)/ {unexpected++} /^DONE / {done++}
     END {exit !(bad == 2 && done == 1 && !unexpected)}' "$O/k10-id.out" || fail "K10-ID: expected two bad id refusals before DONE: $(cat "$O/k10-id.out")"

# K11 the serial slice: the counters of SchedPlan start again after the swap (the same 2 requests before and after).
# The input is a FILE with no QUIT (the form of K10 and e2/MAIN.sh:243), not a fifo: TOY_SER=1 holds the first read until the 5 lines are in the queue (stub/hold_input.hpp), so the 2 requests after the swap
# wait in the keeper and Keep::idle runs them together after SWAPOK. A fifo gave the engine the chance to plan a pass between the 2 writes of the test (HS-2-FLAKE-r0.md: parked 0 with 0.5 ms of jitter).
mk "$O/S" 16 9 "" 42 256 3 ""; printf 'pair.sched.ser 1\npair.sched.ser_slice 0\n' >> "$O/S/pair.txt"; cp "$O/S/pair.txt" "$O/S/pair2.txt"
printf 'BGEN 0 3 slot_read=1 3\nBGEN 1 3 slot_read=1 4\nSWAP_MODEL %s pair=%s\nBGEN 0 3 slot_read=1 3\nBGEN 1 3 slot_read=1 4\n' "$O/S/M.bin" "$O/S/pair2.txt" > "$O/k11.in"
RC=0; env -i STRATA_ONE_PROFILE="$O/S/profile.txt" STRATA_ONE_PC="$O/S/pc.txt" STRATA_ONE_PAIR="$O/S/pair.txt" TOY_SER=1 timeout 20 "$BIN" --serve --model "$O/S/M.bin" --model-facts "$O/S/facts.txt" < "$O/k11.in" > "$O/k11.out" 2> "$O/k11.err" || RC=$?
[ "$RC" = 0 ] || fail "K11: exit $RC: $(cat "$O/k11.out") $(cat "$O/k11.err")"
[ "$(grep -c '^SWAPOK' "$O/k11.out")" = 1 ] && [ "$(grep -c '^BDONE' "$O/k11.out")" = 4 ] || fail "K11: 1 SWAPOK and 4 BDONE lines expected: $(cat "$O/k11.out")"
SCHED=$(grep '^\[one-core\] STATE' "$O/k11.err" | tail -1 | grep -o '"sched":{[^}]*}')
[ "$SCHED" = '"sched":{"via":"one","ser":"1","steps":"6","slices":"2","parked":"3"}' ] || fail "K11: the counters of the serial slice must start again after the swap (steps 6, slices 2, parked 3 for the 2 requests after it): $SCHED"

# K12 the source: ONE place for the rows of a model; the calls that the log cannot show
M=$SRC
[ "$(grep -c 'strata_op_resolve_ov(' "$M")" = 1 ] || fail "K12: the resolve of a model must stand in ONE place (the boot and the swap use it): $(grep -c 'strata_op_resolve_ov(' "$M") calls"
grep -q 'strata_one_ov_clear()' "$M" || fail "K12: a swap must call strata_one_ov_clear()"
grep -q 'cmds.hooks.busy = ' "$M" || fail "K12: cmds.hooks.busy must be set (finding F1)"
grep -q 'slots.set_default_seed(' "$M" || fail "K12: a swap must call slots.set_default_seed(...) (the row pair.serve.seed of the new model)"
grep -q 'draft.clear()' "$M" || fail "K12: a swap must call draft.clear() before the owner objects (chain, lookup) are destroyed"
grep -q 'the_lane()' "$M" && grep -q '>drain()' "$M" || fail "K12: a swap must drain the lane (the_lane()->drain(), Lane::drain) before the family closes"
grep -q 'keep.set_unloaded(!back)' "$M" || fail "K12: the state unloaded of the keeper follows the roll back: keep.set_unloaded(!back)"
grep -q 'sched = sv::SchedPlan()' "$M" || fail "K12: a swap must reset all fields of SchedPlan (sched = sv::SchedPlan())"
grep -q 'step.hooks.req_ending = ' "$M" || fail "K12: the hook req_ending must be set from the row of the model (ser 1) or empty (ser 0)"
grep -q 'probe_file' "$M" || fail "K12: the swap must call fam->probe_file"
grep -q 'one_pin_total()' "$M" || fail "K12: the swap must record one_pin_total() (pin_start_b, pin_mid_b)"
grep -q 'vmm_granularity()' "$M" || fail "K12: the group swap must hold vmm_granularity() (vmm_gran_b)"
if grep -q 'getenv' "$M"; then fail "K12: getenv in one_main.cpp"; fi

# K13 the data
(cd "$S/data/one" && sha256sum -c DATA.SHA256 > "$O/sha.out" 2>&1) || fail "K13: DATA.SHA256 does not hold: $(grep -v ': OK$' "$O/sha.out" | head -3)"
Q4=$S/src/qwen4/gen/qwen4.model-facts.txt; INK=$S/data/one/gen/ink.model-facts.txt
for r in "default_thinking 1" "think_start_token_id 248068" "think_end_token_id 248069" "hold_token_id 248069" "eot_token_id 248044"; do grep -q "^$r\$" "$Q4" || fail "K13: the Qwen4 facts lack the row '$r'"; done
for r in "default_thinking 0" "think_start_token_id -1" "think_end_token_id -1" "hold_token_id -1"; do grep -q "^$r\$" "$INK" || fail "K13: the Inkling2 facts lack the row '$r'"; done
for r in "eos_token_id 200006" "eot_token_id 199999"; do [ "$(grep -c "^$r\$" "$INK")" = 1 ] || fail "K13: the Inkling2 facts must hold the row '$r' one time (HS-3: the default stop ids; the seam appends the rows of the model file after them, the later row wins)"; done
for p in ds q4; do grep -q '^pair.keep.max_defer ' "$S/data/one/pair-msi-stealth16-a1vig-$p.txt" || fail "K13: the pair file of $p lacks the row pair.keep.max_defer"; done

# K14 finding B2 of the review HS-2-REV-r0: the swap 1 fails and cannot roll back (opens 2 and 3 fail: unloaded); the swap 2 fails at its open (open 4) and the roll back WORKS (open 5): the old model is open, so it serves.
{ printf '>SWAP_MODEL %s pair=%s\n?^SWAPERR 1\n' "$O/B/M.bin" "$O/B/pair.txt"
  printf '>GEN 30 3\n?^ERR 1\n'
  printf '>SWAP_MODEL %s pair=%s\n?^SWAPERR 2\n' "$O/B/M.bin" "$O/B/pair.txt"
  printf '>GEN 30 3\n?^DONE\\|^ERR 2\n>QUIT\n'; } > "$O/k14.scr"
TOY_FAIL_OPENS=2,3,4 drive "$O/A" "$O/k14.scr"
[ "$RC" = 0 ] || fail "K14: exit $RC: $OUT $ERR"
FA=$(printf '%s\n' "$REF_A" | head -$(printf '%s\n' "$REF_A" | grep -n '^DONE' | head -1 | cut -d: -f1))
[ "$(printf '%s\n' "$OUT" | grep -c '^SWAPERR')" = 2 ] || fail "K14: 2 SWAPERR lines expected: $OUT"
has "$(printf '%s\n' "$OUT" | grep '^SWAPERR' | sed -n 1p)" "rolled_back=0" || fail "K14: the first SWAPERR must say rolled_back=0: $OUT"
has "$(printf '%s\n' "$OUT" | grep '^SWAPERR' | sed -n 2p)" "rolled_back=1" || fail "K14: the second SWAPERR must say rolled_back=1: $OUT"
has "$(segment "$OUT" 1)" "ERR engine_unloaded" || fail "K14: between the swaps a request must give ERR engine_unloaded: $(segment "$OUT" 1)"
[ "$(segment "$OUT" 2)" = "$FA" ] || fail "K14-B2: after a roll back that worked (rolled_back=1) the old model is open and must serve; it gave: [$(segment "$OUT" 2)] against [$FA]"

# K15 finding B3: a slot refusal DURING a swap (the slot_open of the open 2): the wire holds no ERR line before SWAPERR (the text goes to stderr), one SWAPERR, and the old model serves after the roll back. At the start the ERR line stays on stdout (exit 1).
{ printf '>SWAP_MODEL %s pair=%s\n?^SWAPERR 1\n' "$O/B/M.bin" "$O/B/pair.txt"
  reqs 0
  printf '>QUIT\n'; } > "$O/k15.scr"
TOY_FAIL_SLOTS=2 drive "$O/A" "$O/k15.scr"
[ "$RC" = 0 ] || fail "K15: exit $RC: $OUT $ERR"
[ "$(printf '%s\n' "$OUT" | awk '/^SWAPERR/{exit} /^ERR/{n++} END{print n+0}')" = 0 ] || fail "K15-B3: an ERR line stands on the wire before SWAPERR (the front breaks on it and opens its swap gate too early): $(printf '%s\n' "$OUT" | grep '^ERR\|^SWAPERR' | tr '\n' '|')"
[ "$(printf '%s\n' "$OUT" | grep -c '^ERR')" = 0 ] || fail "K15: no ERR line on the wire in the whole run: $(printf '%s\n' "$OUT" | grep '^ERR' | tr '\n' '|')"
[ "$(printf '%s\n' "$OUT" | grep -c '^SWAPERR')" = 1 ] && has "$OUT" "rolled_back=1" || fail "K15: exactly one SWAPERR with rolled_back=1 expected: $(printf '%s\n' "$OUT" | grep '^SWAPERR')"
has "$ERR" "ERR alloc_slot 0: refused" || fail "K15: the text of the refusal must go to stderr during a swap: $ERR"
[ "$(segment "$OUT" 1 | head -$(printf '%s\n' "$REF_A" | wc -l))" = "$REF_A" ] || fail "K15: after the roll back the tokens must be the tokens of A: $(segment "$OUT" 1)"
printf '>QUIT\n' > "$O/k15b.scr"
TOY_FAIL_SLOTS=1 drive "$O/A" "$O/k15b.scr" 2> /dev/null
[ "$RC" = 1 ] || fail "K15: a slot refusal at the start must end the program with exit 1, it gave $RC: $OUT $ERR"
has "$OUT" "ERR alloc_slot 0: refused" || fail "K15: at the start the ERR line of the refusal stays on stdout: [$OUT]"

# K16 finding S1: a bind call of the family (serve_bind) that sets the swap hooks of the model must not replace the hooks of the engine: the second swap works too (the bind call runs again in each swap).
{ printf '>SWAP_MODEL %s pair=%s\n?^SWAP 1\n' "$O/B/M.bin" "$O/B/pair.txt"
  printf '>SWAP_MODEL %s\n?^SWAP 2\n' "$O/A/M.bin"
  printf '>GEN 30 3\n?^DONE 1\n>QUIT\n'; } > "$O/k16.scr"
TOY_HIJACK=1 drive "$O/A" "$O/k16.scr"
[ "$RC" = 0 ] || fail "K16: exit $RC: $OUT $ERR"
[ "$(printf '%s\n' "$OUT" | grep -c '^SWAPOK')" = 2 ] && ! has "$OUT" "SWAPERR" || fail "K16-S1: 2 SWAPOK and no SWAPERR expected (the hooks of the family replaced the hooks of the engine?): $(printf '%s\n' "$OUT" | grep '^SWAP')"

# K17 finding S2: a model file name with a space or a percent sign: SWAPOK writes the name in the percent form of the input (%20, %25), so the line stays a list of key=value words and the name decodes to the file.
cp "$O/B/M.bin" "$O/B/M x.bin"; cp "$O/A/M.bin" "$O/A/M%z.bin"
{ printf '>SWAP_MODEL %s pair=%s\n?^SWAPOK 1\n' "$O/B/M%20x.bin" "$O/B/pair.txt"
  printf '>SWAP_MODEL %s\n?^SWAPOK 2\n' "$O/A/M%25z.bin"
  printf '>QUIT\n'; } > "$O/k17.scr"
drive "$O/A" "$O/k17.scr"
[ "$RC" = 0 ] || fail "K17: exit $RC: $OUT $ERR"
SOK1=$(printf '%s\n' "$OUT" | grep '^SWAPOK' | sed -n 1p); SOK2=$(printf '%s\n' "$OUT" | grep '^SWAPOK' | sed -n 2p)
has "$SOK1 " " model=M%20x.bin " || fail "K17-S2: the name 'M x.bin' must stand as model=M%20x.bin: $SOK1 / $(printf '%s\n' "$OUT" | grep '^SWAPERR')"
has "$SOK2 " " model=M%25z.bin " || fail "K17-S2: the name 'M%z.bin' must stand as model=M%25z.bin: $SOK2 / $(printf '%s\n' "$OUT" | grep '^SWAPERR')"
for s in "$SOK1" "$SOK2"; do printf '%s\n' "$s" | awk '{ for (i = 2; i <= NF; ++i) if ($i !~ /=/) bad = 1 } END { exit bad }' || fail "K17-S2: a word of the SWAPOK line is no key=value word: $s"; done

# K18 finding S5: the default seed is the row pair.serve.seed of the model that is open (the boot, after a swap, after the way back). A request with no seed gives the tokens of the same request with seed=<that row>. The rows (42 for A, 77 for B)
# are the data of this test: no run of the program under test makes the reference (a hard coded seed in wire_model changed REF_B of K2 in the same way and stayed hidden).
toks() { printf '%s\n' "$1" | awk '/^T /{ t = t $2 "," } /^DONE/{ print t; t = "" }'; }   # the tokens of each request, one line each
seedreqs() { local k=$1 a=$2 b=$3   # the default seed, the seed a, the seed b: each request waits for its DONE
    printf '>GEN 8 temperature=3 3\n?^DONE %d\n' $((k + 1))
    printf '>GEN 8 temperature=3 seed=%s 3\n?^DONE %d\n' "$a" $((k + 2))
    printf '>GEN 8 temperature=3 seed=%s 3\n?^DONE %d\n' "$b" $((k + 3)); }
{ seedreqs 0 42 77
  printf '>SWAP_MODEL %s pair=%s\n?^SWAPOK 1\n' "$O/B/M.bin" "$O/B/pair.txt"
  seedreqs 3 77 42
  printf '>SWAP_MODEL %s\n?^SWAPOK 2\n' "$O/A/M.bin"
  seedreqs 6 42 77
  printf '>QUIT\n'; } > "$O/k18.scr"
drive "$O/A" "$O/k18.scr"
[ "$RC" = 0 ] || fail "K18: exit $RC: $OUT $ERR"
SD=$(toks "$OUT")
[ "$(printf '%s\n' "$SD" | wc -l)" = 9 ] || fail "K18: 9 requests expected: $SD"
sd() { printf '%s\n' "$SD" | sed -n "$1p"; }
for p in "1 2 3 A boot" "4 5 6 B swap" "7 8 9 A way-back"; do
    set -- $p
    [ "$(sd $1)" != "$(sd $3)" ] || fail "K18: the seeds 42 and 77 give the same tokens ($4): the test cannot see a wrong seed: $(sd $1)"
    [ "$(sd $1)" = "$(sd $2)" ] || fail "K18-S5: after the $5 on the model $4 a request with no seed must run with the seed row of that model: default [$(sd $1)] against the explicit seed row [$(sd $2)] (seed of the other model: [$(sd $3)])"
done

# K19 the boot baseline (findings HS3-B1 and HS4-B1): a family whose caller loads the model BEFORE the core start gives the card state of before that load in boot_set, boot_free_mib and boot_pin_b (TOY_BOOT=1: 12345 MiB and 4096 bytes;
# the card of this test reads 15000 MiB free and no pin). The rows vram_free_boot_mib and pin_start_b of EVERY swap are the values of the family, and the check of the pin ledger after the close compares with them.
# With TOY_BOOT unset the rows are the card reads of the start (K5: 15000 and 0).
{ printf '>SWAP_MODEL %s pair=%s\n?^SWAPOK 1\n' "$O/B/M.bin" "$O/B/pair.txt"
  printf '>SWAP_MODEL %s\n?^SWAPOK 2\n' "$O/A/M.bin"
  printf '>QUIT\n'; } > "$O/k19.scr"
TOY_BOOT=1 TOY_PIN_CLOSE=1 drive "$O/A" "$O/k19.scr"
[ "$RC" = 0 ] || fail "K19: exit $RC: $OUT $ERR"
SWB=$(printf '%s\n' "$ERR" | grep '^\[one-core\] STATE' | grep -o '"swap":{[^}]*}')
[ "$(printf '%s\n' "$SWB" | grep -c .)" = 2 ] || fail "K19: 2 swap rows expected: [$SWB]"
for n in 1 2; do
    R=$(printf '%s\n' "$SWB" | sed -n "${n}p")
    has "$R" '"vram_free_boot_mib":"12345"' || fail "K19-BOOT: swap $n: vram_free_boot_mib must be the value of the family (12345), not the card read of the start: $R"
    has "$R" '"pin_start_b":"4096"' || fail "K19-BOOT: swap $n: pin_start_b must be the value of the family (4096), not the ledger of the start: $R"
    has "$R" '"pin_mid_b":"4096"' || fail "K19: swap $n must restore the nonzero baseline: $R"
done

# K23: keep the original K19 mismatch (4096 -> 0), including a retry while unloaded.
{ printf '>SWAP_MODEL %s pair=%s\n?^SWAP 1\n' "$O/B/M.bin" "$O/B/pair.txt"
  printf '>SWAP_MODEL %s\n?^SWAP 2\n' "$O/A/M.bin"
  printf '>GEN 30 3\n?^\\(ERR\\|DONE\\) 1\n>QUIT\n'; } > "$O/k23.scr"
TOY_BOOT=1 drive "$O/A" "$O/k23.scr"
[ "$RC" = 0 ] && [ "$(printf '%s\n' "$OUT" | grep -c '^SWAPERR .*pin.*rolled_back=0$')" = 2 ] &&
    [ "$(printf '%s\n' "$OUT" | grep -c '^TOYOPEN')" = 1 ] && has "$OUT" 'ERR engine_unloaded' &&
    ! has "$OUT" 'SWAPOK' && ! has "$ERR" '"swap":' || fail "K23: unbalanced close or retry admitted a load: $OUT"
[ "$(printf '%s\n' "$ERR" | grep -c 'the pin ledger is 0 bytes after the close, it was 4096 bytes at the start')" = 2 ] || fail "K19-BOOT: the check of the pin ledger after the close must compare with the value of the family (4096): $(printf '%s\n' "$ERR" | grep 'pin ledger')"

# A failed bind closes B with a new pin. The old model cannot be reopened on that ledger.
{ printf '>SWAP_MODEL %s pair=%s\n?^SWAP 1\n' "$O/B/M.bin" "$O/B/pair.txt"
  printf '>GEN 30 3\n?^\\(ERR\\|DONE\\) 1\n>QUIT\n'; } > "$O/k23b.scr"
TOY_PIN_CLOSE=2 TOY_BIND_FAIL=2 TOY_TRACE="$O/ledger" drive "$O/A" "$O/k23b.scr"
[ "$RC" = 0 ] && [ "$(printf '%s\n' "$OUT" | grep -c '^TOYOPEN')" = 2 ] &&
    has "$OUT" 'toy refuses the bind #2' && has "$OUT" 'rolled_back=0' && has "$OUT" 'ERR engine_unloaded' &&
    ! has "$OUT" 'SWAPOK' && ! has "$ERR" '"swap":' && ! has "$ERR" '"read_slot_rows"' || fail "K23: unsafe rollback after pin leak: $OUT"
grep '"tp":"LM"' "$O"/ledger.*.jsonl | grep -q '"vf_mib":15000.000,"pin_mib":0.003,' || fail "K23: missing LM for the 4096-byte leak"

# K20 the close after spec (finding HS4-B3, the core part): TOY_LOAD_IN_SPEC=1 makes the toy load its model in spec, before open. The core calls close for a family that did spec when the start or a swap fails after spec and before open worked
# (a refused pair=, a failed roll back, a fault at the start) and at the end of the run: ONE close for each load (TOYLOAD n, TOYCLOSE), and no call that finds nothing to close (TOYCLOSE0: a second call).
closeseq() { printf '%s\n' "$1" | grep '^TOYLOAD\|^TOYCLOSE\|^SWAPOK\|^SWAPERR' | cut -d' ' -f1 | tr '\n' ' '; }
cp "$O/B/pair.txt" "$O/B/pair_bad.txt"; sed -i '/^pair\.serve\.top_k_cap /d' "$O/B/pair_bad.txt"   # a pair file that the resolver takes and that MAIN refuses after the spec call (step 6b: the serve row is missing)
# (a) the good way: 2 swaps and QUIT. Each swap closes the old model, loads the new one in spec; QUIT closes the last one.
{ printf '>SWAP_MODEL %s pair=%s\n?^SWAPOK 1\n' "$O/B/M.bin" "$O/B/pair.txt"
  printf '>SWAP_MODEL %s\n?^SWAPOK 2\n>QUIT\n' "$O/A/M.bin"; } > "$O/k20a.scr"
TOY_LOAD_IN_SPEC=1 drive "$O/A" "$O/k20a.scr"
[ "$RC" = 0 ] || fail "K20: exit $RC: $OUT $ERR"
[ "$(closeseq "$OUT")" = "TOYLOAD TOYCLOSE TOYLOAD SWAPOK TOYCLOSE TOYLOAD SWAPOK TOYCLOSE " ] || fail "K20-QUIT: each load has one close, the last one at QUIT: [$(closeseq "$OUT")]"
# (b) a refused pair= after spec: the swap loaded B in spec, the fault comes at step 6b, the roll back loads A again. B must be closed before A loads.
{ printf '>SWAP_MODEL %s pair=%s\n?^SWAPERR 1\n' "$O/B/M.bin" "$O/B/pair_bad.txt"
  printf '>GEN 30 3\n?^DONE 1\n>QUIT\n'; } > "$O/k20b.scr"
TOY_LOAD_IN_SPEC=1 drive "$O/A" "$O/k20b.scr"
[ "$RC" = 0 ] || fail "K20: exit $RC: $OUT $ERR"
has "$(printf '%s\n' "$OUT" | grep '^SWAPERR')" "top_k_cap" && has "$OUT" "rolled_back=1" || fail "K20: the swap with the bad pair file must fail at the row pair.serve.top_k_cap with rolled_back=1: $(printf '%s\n' "$OUT" | grep '^SWAPERR')"
[ "$(closeseq "$OUT")" = "TOYLOAD TOYCLOSE TOYLOAD TOYCLOSE TOYLOAD SWAPERR TOYCLOSE " ] || fail "K20-CLOSE: a refused pair= after spec must close the model that spec loaded (B) before the roll back: [$(closeseq "$OUT")]"
FA=$(printf '%s\n' "$REF_A" | head -$(printf '%s\n' "$REF_A" | grep -n '^DONE' | head -1 | cut -d: -f1))
[ "$(segment "$OUT" 1)" = "$FA" ] || fail "K20: after the roll back the model A must serve: [$(segment "$OUT" 1)] against [$FA]"
# (c) a failed roll back: B fails at its open (open 2), the roll back fails at its open (open 3). Both models that spec loaded are closed, the engine is unloaded, and QUIT closes nothing a second time.
{ printf '>SWAP_MODEL %s pair=%s\n?^SWAPERR 1\n' "$O/B/M.bin" "$O/B/pair.txt"
  printf '>GEN 30 3\n?^ERR 1\n>QUIT\n'; } > "$O/k20c.scr"
TOY_LOAD_IN_SPEC=1 TOY_FAIL_OPENS=2,3 drive "$O/A" "$O/k20c.scr"
[ "$RC" = 0 ] || fail "K20: exit $RC: $OUT $ERR"
has "$OUT" "rolled_back=0" && has "$OUT" "ERR engine_unloaded" || fail "K20: the roll back must fail (rolled_back=0) and a request must give ERR engine_unloaded: $OUT"
[ "$(closeseq "$OUT")" = "TOYLOAD TOYCLOSE TOYLOAD TOYCLOSE TOYLOAD TOYCLOSE SWAPERR " ] || fail "K20-CLOSE: a failed roll back must close the model that spec loaded, and QUIT must not close again: [$(closeseq "$OUT")]"
# (c2) the same, then a good swap: the engine loads again and QUIT closes that model.
{ printf '>SWAP_MODEL %s pair=%s\n?^SWAPERR 1\n' "$O/B/M.bin" "$O/B/pair.txt"
  printf '>GEN 30 3\n?^ERR 1\n'
  printf '>SWAP_MODEL %s pair=%s\n?^SWAPOK 1\n>QUIT\n' "$O/B/M.bin" "$O/B/pair.txt"; } > "$O/k20c2.scr"
TOY_LOAD_IN_SPEC=1 TOY_FAIL_OPENS=2,3 drive "$O/A" "$O/k20c2.scr"
[ "$RC" = 0 ] || fail "K20: exit $RC: $OUT $ERR"
[ "$(closeseq "$OUT")" = "TOYLOAD TOYCLOSE TOYLOAD TOYCLOSE TOYLOAD TOYCLOSE SWAPERR TOYLOAD SWAPOK TOYCLOSE " ] || fail "K20-CLOSE: after a failed roll back a good swap loads once and QUIT closes it once: [$(closeseq "$OUT")]"
# (d) a fault at the START after spec (the boot pair file has no serve row): exit 2, and the model that spec loaded is closed before the exit.
mk "$O/NB" 16 9 "" 42 256 3 ""; sed -i '/^pair\.serve\.top_k_cap /d' "$O/NB/pair.txt"
printf '>QUIT\n' > "$O/k20d.scr"
TOY_LOAD_IN_SPEC=1 drive "$O/NB" "$O/k20d.scr" 2> /dev/null
[ "$RC" = 2 ] && has "$ERR" "top_k_cap" || fail "K20: a boot pair file with no serve row must end the program with exit 2 and name the row: rc $RC: $ERR"
[ "$(closeseq "$OUT")" = "TOYLOAD TOYCLOSE " ] || fail "K20-CLOSE: a fault at the start after spec must close the model that spec loaded: [$(closeseq "$OUT")]"
# (e) the switch unset: the same swap as (b) gives the lines of before (the close of a family that holds nothing is silent and no TOYLOAD stands on the wire): 2 closes (the swap, QUIT).
TOY_LOAD_IN_SPEC= drive "$O/A" "$O/k20b.scr"
[ "$RC" = 0 ] && [ "$(printf '%s\n' "$OUT" | grep -c '^TOYCLOSE')" = 2 ] && ! has "$OUT" "TOYLOAD" && ! has "$OUT" "TOYCLOSE0" || fail "K20: with TOY_LOAD_IN_SPEC unset a family that loads nothing in spec must show nothing new (2 TOYCLOSE, no TOYLOAD, no TOYCLOSE0): rc $RC: $(printf '%s\n' "$OUT" | grep '^TOY' | tr '\n' '|')"

# K25: disk < family boot < probe < explicit rows, including a partial file.
# A failed open must re-resolve the last successful swap, including its SET predicate.
mk "$O/facts-C" 16 9 6 42 256 3 ""
mk "$O/facts-D" 20 11 "" 77 128 1 ""
printf 'num_experts_per_tok 1\nexpert_bytes 1024\n' >> "$O/facts-C/facts.txt"
printf 'm.pack_dir D\nm.hidden_size 32\nm.num_experts_per_tok 4\nm.expert_bytes 4096\n' >> "$O/facts-D/M.bin"
grep -E '^(arch |num_hidden_layers |reserve\.)' "$O/facts-C/facts.txt" > "$O/override.txt"
printf 'hidden_size 64\nm.num_experts_per_tok 8\nexpert_bytes 8192\ntoy.width 5\neos_token_id 13\n' >> "$O/override.txt"
{ printf '>SWAP_MODEL %s\n?^SWAPOK 1\n' "$O/facts-D/M.bin"
  printf '>SWAP_MODEL %s facts=%s\n?^SWAPOK 2\n' "$O/facts-D/M.bin" "$O/override.txt"
  printf '>GEN 30 3\n?^DONE 1\n'
  printf '>SWAP_MODEL %s\n?^SWAPERR 1\n' "$O/facts-C/M.bin"
  printf '>GEN 30 3\n?^DONE 2\n>QUIT\n'; } > "$O/k25.scr"
TOY_BOOT_FACTS=1 TOY_FAIL_OPENS=4 drive "$O/facts-C" "$O/k25.scr"
observed=$(printf '%s\n' "$OUT" | grep -E '^TOYFACT|^SWAP')
echo "K25 $observed"
[ "$RC" = 0 ] && has "$observed" 'rolled_back=1' && has "$observed" 'toy open refused #4' || fail "K25 rollback: $observed"
[ "$(printf '%s\n' "$observed" | grep '^TOYFACT')" = 'TOYFACT 16 16 2 2048
TOYFACT 20 32 4 4096
TOYFACT 20 64 8 8192
TOYFACT 16 16 2 2048
TOYFACT 20 64 8 8192' ] || fail "K25 resolved vocab, hidden, top_k, bytes: $observed"
[ "$(printf '%s\n' "$observed" | grep '^SWAPOK ' | grep -o 'stop_ids=[^ ]*')" = 'stop_ids=11
stop_ids=13' ] || fail "K25 target stops: $observed"
has "$OUT" 'TOYOPEN 2 M.bin sw=-' && has "$OUT" 'TOYOPEN 3 M.bin sw=1' && has "$OUT" 'TOYOPEN 5 M.bin sw=1' || fail "K25 SET: $OUT"
[ "$(segment "$OUT" 2)" = "$(segment "$OUT" 3)" ] && has "$(segment "$OUT" 3)" 'DONE ' || fail "K25 served tokens after rollback: $OUT"

# K26: an explicit path equal to --model-facts still overrides the probe and the in-memory boot rows.
# An incompatible file must be refused before closing the current model.
printf 'hidden_size 24\0bad\n' > "$O/binary.facts"
{ printf '>SWAP_MODEL %s facts=%s\n?^SWAPOK 1\n' "$O/facts-C/M.bin" "$O/facts-C/facts.txt"
  printf '>SWAP_MODEL %s facts=%s\n?^SWAPERR 1\n>QUIT\n' "$O/facts-D/M.bin" "$O/binary.facts"; } > "$O/k26.scr"
TOY_BOOT_FACTS=1 drive "$O/facts-C" "$O/k26.scr"
[ "$RC" = 0 ] && has "$OUT" 'TOYFACT 16 8 1 1024' && has "$OUT" 'SWAPOK ' || fail "K26 explicit boot path: $OUT"
[ "$(printf '%s\n' "$OUT" | awk '/^SWAPERR/{print n;exit} /^TOYCLOSE/{n++}')" = 1 ] && has "$OUT" "binary.facts" || fail "K26 incompatible facts must fail before drain: $OUT"

# K29: two compatible packs. Neither spelling of pack_dir may redirect the probed pack.
mkdir -p "$O/pack-a" "$O/pack-b"
printf 'm.vocab 16\nm.eos_token_id 9\nm.pack_dir %s\n' "$O/pack-a" > "$O/pack-a/model.txt"
printf 'm.vocab 16\nm.eos_token_id 11\nm.pack_dir %s\n' "$O/pack-b" > "$O/pack-b/model.txt"
printf 'pack_dir %s\n' "$O/pack-a" > "$O/plain.txt"
printf 'm.pack_dir %s\n' "$O/pack-a" > "$O/qualified.txt"
printf 'm.pack_dir %s\neos_token_id 13\n' "$O/pack-b" > "$O/match.txt"
{ printf '>SWAP_MODEL %s\n?^SWAP 1\n' "$O/pack-a"
  printf '>SWAP_MODEL %s facts=%s\n?^SWAP 2\n>GEN 30 3\n?^DONE 1\n' "$O/pack-b" "$O/plain.txt"
  printf '>SWAP_MODEL %s facts=%s\n?^SWAP 3\n>GEN 30 3\n?^DONE 2\n' "$O/pack-b" "$O/qualified.txt"
  printf '>SWAP_MODEL %s facts=%s\n?^SWAP 4\n>QUIT\n' "$O/pack-b" "$O/match.txt"; } > "$O/k29.scr"
drive "$O/A" "$O/k29.scr"
observed=$(printf '%s\n' "$OUT" | grep -E '^TOY(PACK|OPEN|CLOSE)|^SWAP|^DONE')
echo "K29 $observed"
[ "$RC" = 0 ] && [ "$(printf '%s\n' "$observed" | grep -c '^SWAPERR .*m\.pack_dir')" = 2 ] || fail "K29 conflicting pack_dir must be refused: $observed"
[ "$(printf '%s\n' "$observed" | awk '/^TOYCLOSE/{n++} /^DONE/{print n}')" = $'1\n1' ] && [ "$(printf '%s\n' "$observed" | grep -c '^TOYOPEN')" = 3 ] || fail "K29 refusal must not close or reopen: $observed"
[ "$(segment "$OUT" 2)" = "$FIRST_A" ] && [ "$(segment "$OUT" 3)" = "$FIRST_A" ] || fail "K29 pack A must keep serving: $OUT"
[ "$(printf '%s\n' "$observed" | grep '^TOYPACK ')" = "TOYPACK $O/pack-a
TOYPACK $O/pack-b" ] && [ "$(printf '%s\n' "$observed" | grep '^SWAPOK ' | grep -o 'stop_ids=[^ ]*')" = $'stop_ids=9\nstop_ids=13' ] || fail "K29 matching pack and explicit EOS: $observed"

# K22 finding N4 of the review HS-2-REV-r1: the roll back fails INSIDE wire_model, after the open of the old model worked (the swap to B fails at its open 2; TOY_BIND_FAIL=2: the 2nd call of serve_bind refuses, it is the one of the roll back).
# The old model is open then, so the engine must close it before it says SWAPERR rolled_back=0 (the card holds no model while the engine is unloaded): 2 TOYCLOSE before the SWAPERR line, and a free card at the start of the next swap.
{ printf '>SWAP_MODEL %s pair=%s\n?^SWAPERR 1\n' "$O/B/M.bin" "$O/B/pair.txt"
  printf '>GEN 30 3\n?^ERR 1\n'
  printf '>SWAP_MODEL %s pair=%s\n?^SWAPOK 1\n' "$O/B/M.bin" "$O/B/pair.txt"
  printf '>QUIT\n'; } > "$O/k22.scr"
TOY_FAIL_OPENS=2 TOY_BIND_FAIL=2 drive "$O/A" "$O/k22.scr"
[ "$RC" = 0 ] || fail "K22: exit $RC: $OUT $ERR"
has "$(printf '%s\n' "$OUT" | grep '^SWAPERR')" "rolled_back=0" && has "$OUT" "toy refuses the bind #2" || fail "K22: the roll back must fail inside serve_bind (rolled_back=0): $(printf '%s\n' "$OUT" | grep '^SWAPERR')"
[ "$(printf '%s\n' "$OUT" | awk '/^SWAPERR/{exit} /^TOYCLOSE/{n++} END{print n+0}')" = 2 ] || fail "K22-N4: a roll back that fails after the open of the old model worked must close that model before SWAPERR (2 TOYCLOSE before it: the swap, the failed roll back): $(printf '%s\n' "$OUT" | grep '^TOY\|^SWAP' | tr '\n' '|')"
has "$(printf '%s\n' "$ERR" | grep '^\[one-core\] STATE' | grep -o '"swap":{[^}]*}' | tail -1)" '"vram_free_before_mib":"15000"' || fail "K22-N4: the card must hold no model when the next swap starts (vram_free_before_mib 15000): $(printf '%s\n' "$ERR" | grep '^\[one-core\] STATE' | grep -o '"swap":{[^}]*}')"
has "$OUT" "SWAPOK" || fail "K22: the good swap after the failed roll back must load: $OUT"
# K27 HSPARK: same facts and image layout throughout. Each swap sees one file
# parked by overwriting slot 0. Only the identical shard list may read it back.
mk "$O/C" 16 9 "" 42 256 3 ""
printf 'keep.ckpt_min_prompt 2\npark.cap_mib 1\npark.min_tokens 1\n' >> "$O/C/pair.txt"
for d in left right; do
    mkdir -p "$O/$d/pack"
    cp "$O/C/M.bin" "$O/$d/pack/model.txt"
    printf '%s' x > "$O/$d/tail.bin"
done
{
    n=0
    for target in "--model $O/C/M.bin --model $O/left/tail.bin" "--model $O/C/M.bin --model $O/right/tail.bin" "$O/left/pack" "$O/right/pack"; do
        printf '>GEN 2 3,4,5,6\n?^DONE %d\n>GEN 2 7,6,5,4\n?^DONE %d\n' $((2*n+1)) $((2*n+2))
        n=$((n+1))
        printf '>SWAP_MODEL %s\n?^SWAP %d\n' "$target" "$n"
    done
    printf '>QUIT\n'
} > "$O/k27.scr"
TOY_PARK="$O/cache" drive "$O/C" "$O/k27.scr" --model "$O/left/tail.bin"
[ "$RC" = 0 ] && [ "$(grep -c '^SWAPOK' <<< "$OUT")" = 4 ] && [ "$(grep -c '^DONE' <<< "$OUT")" = 8 ] || fail "K27: $OUT $ERR"
park_counts() { sed -n 's/.*conversation cache on: .*, \([0-9]*\) conversation file(s).*(\([0-9]*\) of another build.*/\1:\2/p' <<< "$ERR" | paste -sd ' '; }
counts=$(park_counts)
[ "$counts" = "0:0 1:0 0:1 0:1 0:1" ] || fail "K27: files:foreign at boot, same, changed tail, pack, same basename pack: $counts / $(grep 'conversation' <<< "$ERR")"
# K28 Keep the pack path, file count and first file fixed. Resize only a nested shard.
mkdir -p "$O/right/pack/parts"
printf x > "$O/right/pack/parts/last.bin"
printf '>GEN 2 3,4,5,6\n?^DONE 1\n>QUIT\n' > "$O/k28.scr"
TOY_PARK="$O/member" drive "$O/C" "$O/k28.scr" --model "$O/right/pack"
[ "$RC" = 0 ] && has "$OUT" DONE || fail "K28: $OUT $ERR"
printf y >> "$O/right/pack/parts/last.bin"
TOY_PARK="$O/member" drive "$O/C" "$O/q.scr" --model "$O/right/pack"
[ "$RC" = 0 ] && [ "$(park_counts)" = "0:1" ] || fail "K28: nested shard changed: $(park_counts)"
echo "HSPARK files:foreign $counts nested $(park_counts)"
[ "$NFAIL" = 0 ] || exit 1
echo "PASS SWAP-MAIN"
