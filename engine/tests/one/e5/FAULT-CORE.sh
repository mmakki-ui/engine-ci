#!/bin/bash
# FAULT-CORE.sh - unit U-FAULT-CORE: the per-request fault of the ONE loop (host test). ASD-STE100.
# Plan: desk/qwen4/plan/EXECUTION-PLAN.md correction 7 (finding F1 of desk/qwen4/plan/reviews/U5C-r0.md); gates G4 and G5, target claim 1.
# Needs g++ only (no CUDA, no model, no box). It builds the real src/one/one_main.cpp with the toy family (tests/one/e2/toy_family.hpp) and one wrapper of the family
# step (below). The wrapper is a family that reports the fault of a request: it returns STRATA_FAM_STEP_FAULT and names the slot (core/one_family.hpp).
# Each case runs the real core loop and reads the protocol lines, the exit code and the STATE line.
# Cases:
#   PLAIN  the control: 2 slots, no fault: both slots end with BDONE, exit 0, no req_faults in the STATE line (the STATE line of today)
#   FIRST  slot 1 fails in its first step: ONE ERR line, no DONE, no BADM, no BDONE and no token for slot 1; slot 0 ends with BDONE; exit 0; the slot works again
#   LATER  slot 1 fails in its third step (after its admit): ONE ERR line, no token and no BDONE after it; slot 0 ends with BDONE; exit 0; the slot works again
#   BOTH   both slots fail in the same step: 2 ERR lines (one for each slot), no BDONE; the loop stays alive; the 2 slots work again
#   SOLO   a GEN request fails: ONE ERR line, no T line and no DONE; the next GEN request runs to its DONE
#   CONTRACT  a family that breaks the contract of the fault (no slot named, a slot that has no row in the pass, an unknown code): exit 2 and a [one-fault] line, never a silent skip
#   DUP    two records for one slot: ONE ERR line
#   HOOKS  (in process, no main) the Step against a scripted family: the order of the hooks and the ERR line, the state of the failed slot, last_slots, the validation of the records before any request ends, the text of the reason
#   OLD    a family that returns -1 (all families of today): exit 1 and "fatal GPU error: family step failed" (the process still ends)
# On a core with no per-request fault the wrapper can only return -1: the cases FIRST, LATER, BOTH, SOLO and CONTRACT fail on it (exit 1: the whole process ended).
# It prints PASS FAULT-CORE and exits 0, or it prints each failed check and exits 1. Run from any folder in WSL or Linux.
# FC_ENGINE (default: the engine folder of this test): the engine folder whose src and include are built; a copy of the base gives the failing-first run.
set -u
D=$(cd "$(dirname "$0")" && pwd)
S=$(cd "$D/../../.." && pwd)            # the engine folder of this test
E=${FC_ENGINE:-$S}                      # the engine folder under test
T=$S/tests/one/e2                       # toy_family.hpp
SRC=$E/src/one/one_main.cpp
O=${TMPDIR:-/tmp}/fault_core_test.$$
mkdir -p "$O"
PIDS=""
cleanup() { for p in $PIDS; do kill "$p" 2>/dev/null; done; exec 3>&- 2>/dev/null; rm -rf "$O"; }
trap cleanup EXIT
F="-std=c++17 -Wall -Wextra -Werror -pthread"
FAILS=0
CASE_FAILS=0
bad() { FAILS=$((FAILS + 1)); CASE_FAILS=$((CASE_FAILS + 1)); echo "  FAIL: $*"; }
case_end() { [ -z "${FC_DEBUG:-}" ] || { echo "--- $1: protocol lines"; protocol | cut -c1-100; echo "--- stderr"; printf "%s
" "$ERR" | cut -c1-200 | tail -4; }; if [ "$CASE_FAILS" = 0 ]; then echo "CASE $1 PASS"; else echo "CASE $1 FAIL ($CASE_FAILS check(s))"; fi; CASE_FAILS=0; }
has() { case "$1" in *"$2"*) return 0;; esac; return 1; }
count() { printf '%s\n' "$1" | grep -c -- "$2"; }   # the count of the lines that match a basic regex
[ -f "$SRC" ] || { echo "FAIL FAULT-CORE: $SRC does not exist"; exit 1; }

# 1 the build: the real one main, the toy family, and a wrapper of its step (the toy file is test code that this unit does not change)
cat > "$O/fc_tu.cpp" <<'CPP'
#define strata_one_family toy_strata_one_family_base
#include "toy_family.hpp"
#undef strata_one_family
#include "strata/core/vmm.hpp"
namespace {
typedef int (*step_fn)(strata_family*, const strata_fam_batch*, strata_fam_out*);
typedef int (*bind_fn)(strata_family*, void*, void*, char*, size_t);
step_fn g_base_step = nullptr;
bind_fn g_base_bind = nullptr;
typedef void (*reset_fn)(strata_family*, int);
reset_fn g_base_reset = nullptr;
void fc_reset(strata_family* f, int slot) { g_base_reset(f, slot); std::printf("FCRESET %d\n", slot); std::fflush(stdout); }   // the order of slot_reset against the ERR line is visible on stdout
int g_calls[8] = {0, 0, 0, 0, 0, 0, 0, 0};   // the calls of step that held a row of the slot
int env_int(const char* n, int d) { const char* v = std::getenv(n); return (v != nullptr && v[0] != 0) ? std::atoi(v) : d; }
bool in_list(const char* list, int s) {   // FC_SLOTS: "1" or "0,1"
    if (list == nullptr) return false;
    for (const char* p = list; *p != 0; ++p) if (*p == '0' + s && (p[1] == 0 || p[1] == ',') && (p == list || p[-1] == ',')) return true;
    return false;
}
// FC_MODE: 0 = no fault. 1 = a request fault for each slot of FC_SLOTS at its call number FC_AT (the calls of step that hold a row of that slot).
// 2 = the contract is broken: STEP_FAULT with no slot named. 3 = STEP_FAULT that names a slot that does not exist (slot 5). 4 = STEP_FAULT with an unknown code. 5 = the family of today: -1.
// 6 = STEP_FAULT that names slot 0 when slot 0 has no row in the pass. 7 = two records for the same slot. 8 = the return value 7 (not STRATA_FAM_STEP_FAULT).
int fc_step(strata_family* f, const strata_fam_batch* b, strata_fam_out* out) {
    const int rc = g_base_step(f, b, out);
    if (rc != 0) return rc;
    const int mode = env_int("FC_MODE", 0);
    if (mode == 0) return 0;
    bool has_row[8] = {false, false, false, false, false, false, false, false};
    for (int i = 0; i < b->n; ++i) if (b->rows[i].slot >= 0 && b->rows[i].slot < 8) has_row[b->rows[i].slot] = true;
    for (int s = 0; s < 8; ++s) if (has_row[s]) ++g_calls[s];
    const char* list = std::getenv("FC_SLOTS");
    const int at = env_int("FC_AT", 1);
    bool fail_slot[8] = {false, false, false, false, false, false, false, false};
    int nf = 0;
    for (int s = 0; s < 8; ++s) if (has_row[s] && in_list(list, s) && g_calls[s] == at) { fail_slot[s] = true; ++nf; }
    if (nf == 0) return 0;
    if (mode == 5) return -1;
    if (mode == 8) return 7;   // a positive value that is not STRATA_FAM_STEP_FAULT: a fatal fault too
    (void) fail_slot;   // a core with no per-request fault does not use it
#ifdef STRATA_FAM_STEP_FAULT
    // the rows of a failed slot hold NaN: a core that reads one of them ends that request as "nonfinite" (a BDONE line), and the test sees it
    float* lg = toy::fam().lg.data();
    int k = 0;
    for (int i = 0; i < b->n; ++i) {
        if (b->rows[i].want_logits == 0) continue;
        if (b->rows[i].slot >= 0 && b->rows[i].slot < 8 && fail_slot[b->rows[i].slot]) for (int j = 0; j < toy::fam().W; ++j) lg[(size_t) k * (size_t) toy::fam().W + (size_t) j] = std::nanf("");
        ++k;
    }
    static strata_fam_slot_fault fl[8];
    static char why[8][64];
    int n = 0;
    for (int s = 0; s < 8; ++s) {
        if (!fail_slot[s]) continue;
        if (s == 1 && env_int("FC_WHY_NL", 0) != 0) std::snprintf(why[n], sizeof why[n], "%s", "test: lost\nDONE 1 1 stop 0 0\r");   // a text with line breaks must not split the ERR line
        else std::snprintf(why[n], sizeof why[n], "test: the read of slot %d was lost", s);
        fl[n].slot = (mode == 3) ? 5 : (mode == 6 ? 0 : s);   // mode 3: a slot that does not exist. mode 6: slot 0, which is in range but has no row in the pass (the test arranges it)
        fl[n].code = (mode == 4) ? 99 : STRATA_FAM_FAULT_REQUEST;
        fl[n].why = why[n];
        ++n;
    }
    if (mode == 7 && n > 0 && n < 8) {   // two records for one slot
        fl[n] = fl[n - 1];
        std::snprintf(why[n], sizeof why[n], "second record");
        fl[n].why = why[n];
        ++n;
    }
    out->faults = fl;
    out->n_faults = (mode == 2) ? 0 : n;
    return STRATA_FAM_STEP_FAULT;
#else
    return -1;   // a core with no per-request fault: a family can only end the process
#endif
}
int fc_bind(strata_family* f, void* keep, void* draft, char* why, size_t nwhy) {
    holdin::hold_input();   // each line of the input is in the queue before the first step: the first step holds all the sessions
    return g_base_bind != nullptr ? g_base_bind(f, keep, draft, why, nwhy) : 0;
}
}  // namespace
strata_family* strata_one_family(void) {
    strata_family* f = toy_strata_one_family_base();
    g_base_step = f->step;
    f->step = fc_step;
    g_base_bind = f->serve_bind;
    f->serve_bind = fc_bind;
    g_base_reset = f->slot_reset;
    f->slot_reset = fc_reset;
    return f;
}
namespace strata::core {
bool vmm_available() { return false; }
uint64_t vmm_granularity() { return 0; }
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
g++ $F -I "$E/src/one" -I "$E/src" -I "$E/include" -I "$T" "$SRC" "$O/fc_tu.cpp" -o "$O/fc_main" > "$O/build.txt" 2>&1 || { cat "$O/build.txt"; echo "FAIL FAULT-CORE: the build of one_main with the toy family"; exit 1; }

# 2 the data files of the core (the same values as tests/one/e2/MAIN.sh, function mk): 2 slots, max context 256, the end token 9
mk() {   # $1 = folder
    mkdir -p "$1"
    printf 'FORM|one-profile-1\nFAMILY|dense|m.num_hidden_layers>0\n' > "$1/profile.txt"
    printf 'pc.gpu.vram_mib 16000\ngpu.alloc_gran_mib 8\ngpu.reserve_boot_mib 64\n' > "$1/pc.txt"
    printf 'reserve.base_mib 88\nreserve.slot_mib 160\nreserve.graph_cap_slots 2\nreserve.ctx_base_tok 32768\nreserve.ctx_step_mib 0\nreserve.swap_guard_mib 16\nmax_slots 2\nserve.max_ctx 256\nserve.seed 42\nkv.align_tokens 16\nkv_fmt_min_ctx 100000\n' > "$1/pair.txt"
    printf 'pair.serve.top_k_cap 128\npair.serve.finite_stride 67\npair.serve.loop_min_len 96\npair.serve.loop_max_period 32\npair.serve.loop_short_period 4\npair.serve.loop_short_reps 24\npair.serve.loop_long_reps 10\npair.serve.top_k_default 64\npair.serve.last_n_default 64\n' >> "$1/pair.txt"   # INT-17 merge (U-FAULT-CORE + U-ADAPT-CORE-2)
    printf 'arch toy\nnum_hidden_layers 4\nhidden_size 8\nvocab 16\neos_token_id 9\ntoy.width 3\nreserve.m_forest_cap 8\nreserve.t1_stage_mib 33\nreserve.kv_move_visit_kb 3.0\nreserve.drafter_slot_mib 0\nreserve.drafter_kv_step_mib 0\n' > "$1/facts.txt"
}
start() {   # $1 = folder; the env FC_* of the caller; stdin = the input. Starts the main in the background. Sets PID.
    local dir=$1
    env -i STRATA_ONE_PROFILE="$dir/profile.txt" STRATA_ONE_PC="$dir/pc.txt" STRATA_ONE_PAIR="$dir/pair.txt" FC_MODE="${FC_MODE:-0}" FC_SLOTS="${FC_SLOTS:-}" FC_AT="${FC_AT:-1}" FC_WHY_NL="${FC_WHY_NL:-}" \
        timeout 30 "$O/fc_main" --model "$dir/m.bin" --model-facts "$dir/facts.txt" > "$dir/out.txt" 2> "$dir/err.txt" <&3 &
    PID=$!
    PIDS="$PIDS $PID"
}
run_file() {   # $1 = folder; stdin = the lines (a file). Sets RC, OUT, ERR.
    local dir=$1
    RC=0
    env -i STRATA_ONE_PROFILE="$dir/profile.txt" STRATA_ONE_PC="$dir/pc.txt" STRATA_ONE_PAIR="$dir/pair.txt" FC_MODE="${FC_MODE:-0}" FC_SLOTS="${FC_SLOTS:-}" FC_AT="${FC_AT:-1}" FC_WHY_NL="${FC_WHY_NL:-}" \
        timeout 30 "$O/fc_main" --model "$dir/m.bin" --model-facts "$dir/facts.txt" > "$dir/out.txt" 2> "$dir/err.txt" || RC=$?
    OUT=$(cat "$dir/out.txt"); ERR=$(cat "$dir/err.txt")
}
waitfor() {   # $1 = file; $2 = a basic regex; wait at most 30 s for a line that matches. 0 = found.
    local i
    for i in $(seq 1 300); do grep -q -- "$2" "$1" && return 0; sleep 0.1; done
    return 1
}
# A run with a fifo: the first lines go in before the main starts (so the first step holds all sessions), the second lines go in when the line $3 is in the output.
run_fifo() {   # $1 = folder; $2 = the first lines; $3 = a regex of the output; $4 = the second lines (with QUIT). Sets RC, OUT, ERR, WAITED (0 = the regex was found).
    local dir=$1
    mkfifo "$dir/in.fifo"
    exec 3<>"$dir/in.fifo"
    printf '%s' "$2" >&3
    start "$dir"
    WAITED=0
    waitfor "$dir/out.txt" "$3" || WAITED=1
    printf '%s' "$4" >&3
    RC=0
    wait "$PID" || RC=$?
    exec 3>&-
    OUT=$(cat "$dir/out.txt"); ERR=$(cat "$dir/err.txt")
}
protocol() { printf '%s\n' "$OUT" | grep -v '^\[one-core\]'; }   # the protocol lines only
slot_lines() { printf '%s\n' "$OUT" | grep "^BT $1 \|^BDONE $1 \|^BADM $1 " | sed 's/^\(BDONE [0-9]* [0-9]* [a-z]*\) .*/\1/'; }

errs() { printf '%s\n' "$ERR" | grep '^\[one-fault\]\|terminate\|Assertion' | head -2 | tr '\n' ';'; }   # the lines of stderr that explain a stop
# Slot 0 has the prompt token 3 and slot 1 has the prompt token 4. The toy gives token + 1 up to the end token 9: slot 0 makes 6 tokens, slot 1 makes 5.
IN2=$'BGEN 0 10 slot_read=1 3\nBGEN 1 10 slot_read=1 4\n'

# ---- PLAIN: the control ----
mk "$O/p"
printf '%sQUIT\n' "$IN2" > "$O/p/in.txt"
FC_MODE=0 run_file "$O/p" < "$O/p/in.txt"
[ "$RC" = 0 ] || bad "PLAIN: exit $RC, not 0: $(errs)"
has "$(slot_lines 0)" "BDONE 0 6 stop" || bad "PLAIN: slot 0 has no BDONE 0 6 stop: $(slot_lines 0 | tr '\n' ';')"
has "$(slot_lines 1)" "BDONE 1 5 stop" || bad "PLAIN: slot 1 has no BDONE 1 5 stop: $(slot_lines 1 | tr '\n' ';')"
has "$ERR" '"req_faults"' && bad "PLAIN: the STATE line holds req_faults with no fault (the STATE line of today changed): $(errs)"
case_end PLAIN

# ---- FIRST: slot 1 fails in its first step; the slot works again ----
mk "$O/a"
FC_MODE=1 FC_SLOTS=1 FC_AT=1 run_fifo "$O/a" "$IN2" '^ERR ' $'BGEN 1 10 slot_read=1 4\nQUIT\n'
[ "$WAITED" = 0 ] || bad "FIRST: no ERR line in the output within 30 s: $OUT"
[ "$RC" = 0 ] || bad "FIRST: exit $RC, not 0 (the whole process ended): $(protocol | tail -2 | tr '\n' ';') $(errs)"
[ "$(count "$OUT" '^ERR ')" = 1 ] || bad "FIRST: $(count "$OUT" '^ERR ') ERR lines, not 1: $(printf '%s\n' "$OUT" | grep '^ERR ' | tr '\n' ';')"
printf '%s\n' "$OUT" | grep '^ERR ' | head -1 | grep -q '^ERR request fault: slot 1: ' || bad "FIRST: the ERR line is not 'ERR request fault: slot 1: <reason>': $(printf '%s\n' "$OUT" | grep '^ERR ' | head -1)"
printf '%s\n' "$OUT" | grep '^ERR ' | grep -q 'fatal GPU error' && bad "FIRST: the ERR line says fatal GPU error (the server ends the engine on that text)"
has "$(slot_lines 0)" "BDONE 0 6 stop" || bad "FIRST: slot 0 did not end with BDONE 0 6 stop: $(slot_lines 0 | tr '\n' ';')"
# In the slot protocol a BGEN line is acknowledged at its admit by "DONE ... admit" and "BADM <slot> 1": that is the accept of the line, not the end of the request. The end of a slot request is its BDONE line.
# So the failed request has: its admit DONE (2 before the ERR line, one for each slot), no token and no BDONE before its ERR line, and no DONE with an end reason (stop, length, nonfinite ...) anywhere.
DONE_BEFORE=$(printf '%s\n' "$OUT" | sed '/^ERR /q' | grep -c '^DONE ')
[ "$DONE_BEFORE" = 2 ] || bad "FIRST: $DONE_BEFORE DONE lines before the ERR line, not 2 (the 2 admits)"
[ "$(printf '%s\n' "$OUT" | grep '^DONE ' | grep -vc ' admit ')" = 0 ] || bad "FIRST: a DONE line with an end reason: $(printf '%s\n' "$OUT" | grep '^DONE ' | grep -v ' admit ' | tr '\n' ';')"
BEFORE=$(printf '%s\n' "$OUT" | sed '/^ERR /q' | grep '^BT 1 \|^BDONE 1 ' | tr '\n' ';')
[ -z "$BEFORE" ] || bad "FIRST: slot 1 has a token or an end line before its ERR line: $BEFORE"
# after the ERR line: the new request of slot 1 runs to its end (the slot state is clean)
AFTER=$(printf '%s\n' "$OUT" | sed '1,/^ERR /d' | grep '^BDONE 1 ' | sed 's/^\(BDONE 1 [0-9]* [a-z]*\) .*/\1/' | tr '\n' ';')
[ "$AFTER" = "BDONE 1 5 stop;" ] || bad "FIRST: the new request of slot 1 did not run to BDONE 1 5 stop (state of the slot not clean?): [$AFTER]"
PREV=$(printf '%s\n' "$OUT" | grep -B1 '^ERR ' | head -1)
[ "$PREV" = "FCRESET 1" ] || bad "FIRST: the family did not get slot_reset(1) just before the ERR line: the line before it is [$PREV]"
has "$ERR" '"req_faults":"1"' || bad "FIRST: the STATE line has no \"req_faults\":\"1\": $(errs)"
case_end FIRST

# ---- LATER: slot 1 fails in its third step, after its admit ----
mk "$O/b"
FC_MODE=1 FC_SLOTS=1 FC_AT=3 run_fifo "$O/b" "$IN2" '^ERR ' $'BGEN 1 10 slot_read=1 4\nQUIT\n'
[ "$WAITED" = 0 ] || bad "LATER: no ERR line in the output within 30 s: $OUT"
[ "$RC" = 0 ] || bad "LATER: exit $RC, not 0 (the whole process ended): $(protocol | tail -2 | tr '\n' ';') $(errs)"
[ "$(count "$OUT" '^ERR ')" = 1 ] || bad "LATER: $(count "$OUT" '^ERR ') ERR lines, not 1: $(printf '%s\n' "$OUT" | grep '^ERR ' | tr '\n' ';')"
has "$(slot_lines 0)" "BDONE 0 6 stop" || bad "LATER: slot 0 did not end with BDONE 0 6 stop: $(slot_lines 0 | tr '\n' ';')"
BEFORE=$(printf '%s\n' "$OUT" | sed '/^ERR /q' | grep '^BT 1 ' | tr '\n' ';')
[ "$BEFORE" = "BT 1 5;BT 1 6;" ] || bad "LATER: the tokens of slot 1 before the ERR line are [$BEFORE], not [BT 1 5;BT 1 6;]"
AFTER=$(printf '%s\n' "$OUT" | sed '1,/^ERR /d' | grep '^BT 1 \|^BDONE 1 ' | sed 's/^\(BDONE 1 [0-9]* [a-z]*\) .*/\1/' | tr '\n' ';')
[ "$AFTER" = "BT 1 5;BT 1 6;BT 1 7;BT 1 8;BT 1 9;BDONE 1 5 stop;" ] || bad "LATER: after the ERR line slot 1 gave [$AFTER], not its new request only (tokens 5 to 9 and one BDONE)"
[ "$(count "$OUT" '^BDONE 1 ')" = 1 ] || bad "LATER: $(count "$OUT" '^BDONE 1 ') BDONE 1 lines, not 1 (the failed request has none)"
case_end LATER

# ---- BOTH: both slots fail in the same step ----
mk "$O/c"
FC_WHY_NL=1 FC_MODE=1 FC_SLOTS=0,1 FC_AT=2 run_fifo "$O/c" "$IN2" '^ERR ' $'BGEN 0 10 slot_read=1 3\nBGEN 1 10 slot_read=1 4\nQUIT\n'
[ "$RC" = 0 ] || bad "BOTH: exit $RC, not 0: $(protocol | tail -2 | tr '\n' ';') $(errs)"
[ "$(count "$OUT" '^ERR ')" = 2 ] || bad "BOTH: $(count "$OUT" '^ERR ') ERR lines, not 2: $(printf '%s\n' "$OUT" | grep '^ERR ' | tr '\n' ';')"
for s in 0 1; do printf '%s\n' "$OUT" | grep -q "^ERR request fault: slot $s: " || bad "BOTH: no ERR line for slot $s"; done
[ "$(count "$OUT" "^DONE 1 1 stop")" = 0 ] || bad "BOTH: the text of the family split the ERR line: a line DONE 1 1 stop 0 0 stands in the output"
printf '%s\n' "$OUT" | grep "^ERR request fault: slot 1: " | grep -q "test: lost DONE 1 1 stop 0 0" || bad "BOTH: the control characters of the text are not changed to spaces: $(printf '%s\n' "$OUT" | grep '^ERR request fault: slot 1' | head -1)"
for s in 0 1; do [ "$(count "$OUT" "^BDONE $s ")" = 1 ] || bad "BOTH: $(count "$OUT" "^BDONE $s ") BDONE $s lines, not 1 (the new request only)"; done
case_end BOTH

# ---- SOLO: a GEN request fails; the next GEN runs ----
mk "$O/s"
FC_MODE=1 FC_SLOTS=0 FC_AT=1 run_fifo "$O/s" $'GEN 6 5,6\n' '^ERR ' $'GEN 6 5,6\nQUIT\n'
[ "$WAITED" = 0 ] || bad "SOLO: no ERR line in the output within 30 s: $(protocol | tail -3 | tr '\n' ';')"
[ "$RC" = 0 ] || bad "SOLO: exit $RC, not 0: $(protocol | tail -2 | tr '\n' ';') $(errs)"
SEQ=$(protocol | grep '^ERR \|^T \|^DONE ' | sed 's/^\(DONE [0-9]* [0-9]*\) .*/\1/; s/^\(ERR request fault: slot 0\):.*/\1/' | tr '\n' ';')
[ "$SEQ" = "ERR request fault: slot 0;T 7;T 8;T 9;DONE 3 2;" ] || bad "SOLO: the lines are [$SEQ], not [ERR request fault: slot 0;T 7;T 8;T 9;DONE 3 2;] (one ERR, no T and no DONE for the failed request)"
case_end SOLO

# ---- CONTRACT: a family that breaks the contract of the fault ends the process with exit 2, never a silent skip ----
mk "$O/k"
printf '%sQUIT\n' "$IN2" > "$O/k/in.txt"
for m in 2 3 4; do
    FC_MODE=$m FC_SLOTS=1 FC_AT=2 run_file "$O/k" < "$O/k/in.txt"
    [ "$RC" = 2 ] || bad "CONTRACT mode $m: exit $RC, not 2: $(protocol | tail -2 | tr '\n' ';')"
    has "$ERR" "[one-fault] family step:" || bad "CONTRACT mode $m: no [one-fault] family step line on stderr: $(errs)"
    printf '%s\n' "$OUT" | grep -q '^ERR fatal GPU error: family step: ' || bad "CONTRACT mode $m: no ERR fatal GPU error line: $(printf '%s\n' "$OUT" | grep '^ERR ' | tr '\n' ';')"
    printf '%s\n' "$OUT" | grep -q '^ERR request fault' && bad "CONTRACT mode $m: a request fault line for a broken fault record"
done
# mode 6: slot 0 ended in its 6th step; in the 8th step of slot 1 (9 tokens) only slot 1 has rows, and the record names slot 0
printf 'BGEN 0 10 slot_read=1 3\nBGEN 1 10 slot_read=1 0\nQUIT\n' > "$O/k/in6.txt"
FC_MODE=6 FC_SLOTS=1 FC_AT=8 run_file "$O/k" < "$O/k/in6.txt"
[ "$RC" = 2 ] || bad "CONTRACT mode 6: exit $RC, not 2 (a record for a slot that has no row in the pass): $(protocol | tail -2 | tr '\n' ';')"
has "$ERR" "[one-fault] family step:" || bad "CONTRACT mode 6: no [one-fault] family step line on stderr: $(errs)"
printf '%s\n' "$OUT" | grep -q '^ERR request fault' && bad "CONTRACT mode 6: a request fault line for a record of a slot with no row"
case_end CONTRACT

# ---- DUP: two records for one slot give ONE ERR line (the first reason) ----
mk "$O/d"
FC_MODE=7 FC_SLOTS=1 FC_AT=3 run_fifo "$O/d" "$IN2" '^ERR ' $'QUIT\n'
[ "$RC" = 0 ] || bad "DUP: exit $RC, not 0: $(protocol | tail -2 | tr '\n' ';') $(errs)"
[ "$(count "$OUT" '^ERR ')" = 1 ] || bad "DUP: $(count "$OUT" '^ERR ') ERR lines, not 1: $(printf '%s\n' "$OUT" | grep '^ERR ' | tr '\n' ';')"
printf '%s\n' "$OUT" | grep '^ERR ' | head -1 | grep -q 'slot 1: test: the read of slot 1 was lost' || bad "DUP: the ERR line does not hold the first reason: $(printf '%s\n' "$OUT" | grep '^ERR ' | head -1)"
has "$ERR" '"req_faults":"1"' || bad "DUP: the STATE line has no \"req_faults\":\"1\" (one failed request): $(errs)"
case_end DUP

# ---- OLD: a family that returns -1 still ends the process (exit 1) ----
mk "$O/o"
FC_MODE=5 FC_SLOTS=1 FC_AT=2 run_file "$O/o" < "$O/k/in.txt"
[ "$RC" = 1 ] || bad "OLD: exit $RC, not 1"
printf '%s\n' "$OUT" | grep -q '^ERR fatal GPU error: family step failed' || bad "OLD: no ERR fatal GPU error: family step failed line: $(printf '%s\n' "$OUT" | grep '^ERR ' | tr '\n' ';')"
FC_MODE=8 FC_SLOTS=1 FC_AT=2 run_file "$O/o" < "$O/k/in.txt"
[ "$RC" = 1 ] || bad "OLD mode 8: exit $RC, not 1 (a return value that is not STRATA_FAM_STEP_FAULT is a fatal fault)"
printf '%s\n' "$OUT" | grep -q '^ERR fatal GPU error: family step failed' || bad "OLD mode 8: no ERR fatal GPU error: family step failed line: $(printf '%s\n' "$OUT" | grep '^ERR ' | tr '\n' ';')"
case_end OLD

# ---- HOOKS: the Step of the core against a scripted family, in process: the hooks and their order, the state of the slots, the records of the fault ----
cat > "$O/hooks_test.cpp" <<'HCPP'
// hooks_test.cpp - the Step of the core against a scripted family: the hooks, the order of the lines, the state of the slots, the records of the fault. Test code only.
#include "one_serve.hpp"

#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <sstream>
#include <string>
#include <unistd.h>
#include <vector>

namespace sv = strata::one::serve;
namespace sm = strata::one::sample;
static int g_fail = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++g_fail; } } while (0)

#ifndef STRATA_FAM_STEP_FAULT   // a core with no per-request fault: the type stands here so that the file builds; the family can only return -1
struct strata_fam_slot_fault { int slot; int code; const char* why; };
#define STRATA_FAM_FAULT_REQUEST 1
#endif

static const int kV = 16;   // the toy vocabulary: the next token is the input token + 1; the end token is 15
static const uint64_t kSeed = 7001;

struct Toy {
    int calls = 0;
    int fault_at = 0;                          // the call of step that reports the fault (1-based; 0 = never)
    std::vector<strata_fam_slot_fault> recs;   // the records of that call
    int n_faults_set = -1;                     // >= 0: n_faults has this value, whatever recs holds
    bool null_logits = false;                  // the family has no rows to give when it reports the fault (logits = NULL; n_logits still counts the rows)
    std::function<void(int)> on_reset;
    std::vector<float> buf;
};
static void toy_reset(strata_family* f, int slot) { Toy* t = static_cast<Toy*>(f->self); if (t->on_reset) t->on_reset(slot); }
static int toy_step(strata_family* f, const strata_fam_batch* b, strata_fam_out* out) {
    Toy* t = static_cast<Toy*>(f->self);
    ++t->calls;
    int nw = 0;
    for (int i = 0; i < b->n; ++i) if (b->rows[i].want_logits) ++nw;
    t->buf.assign(static_cast<size_t>(nw) * kV, 0.0f);
    int k = 0;
    for (int i = 0; i < b->n; ++i) {
        if (!b->rows[i].want_logits) continue;
        t->buf[static_cast<size_t>(k) * kV + static_cast<size_t>((b->rows[i].tok + 1) % kV)] = 50.0f;
        ++k;
    }
    std::memset(out, 0, sizeof *out);
    out->logits = t->buf.data();
    out->n_logits = nw;
    if (t->fault_at > 0 && t->calls == t->fault_at) {
#ifdef STRATA_FAM_STEP_FAULT
        int kk = 0;   // the rows of a named slot hold NaN: a core that reads one of them ends that request as "nonfinite"
        for (int i = 0; i < b->n; ++i) {
            if (!b->rows[i].want_logits) continue;
            for (const strata_fam_slot_fault& r : t->recs)
                if (r.slot == b->rows[i].slot) for (int v = 0; v < kV; ++v) t->buf[static_cast<size_t>(kk) * kV + static_cast<size_t>(v)] = std::nanf("");
            ++kk;
        }
        out->faults = t->recs.empty() ? nullptr : t->recs.data();
        out->n_faults = t->n_faults_set >= 0 ? t->n_faults_set : static_cast<int>(t->recs.size());
        if (t->null_logits) out->logits = nullptr;
        return STRATA_FAM_STEP_FAULT;
#else
        return -1;
#endif
    }
    return 0;
}
static int toy_ok(strata_family*, const strata_one_facts*, char*, size_t) { return 0; }
static int toy_open(strata_family*, const strata_reader*, char*, size_t) { return 0; }
static void toy_close(strata_family*) {}
static const strata_fam_state* toy_spec(strata_family*, int* n) { *n = 0; return nullptr; }
static int toy_slot_open(strata_family*, int) { return 0; }
static int toy_commit(strata_family*, int, int) { return 0; }
static int toy_save(strata_family*, int, int64_t, void*) { return -1; }
static int toy_restore(strata_family*, int, int64_t, const void*) { return -1; }
static strata_family make_toy(Toy* t) {
    strata_family f;
    std::memset(&f, 0, sizeof f);
    f.accepts = toy_ok; f.open = toy_open; f.close = toy_close; f.spec = toy_spec; f.slot_open = toy_slot_open;
    f.slot_reset = toy_reset; f.step = toy_step; f.commit = toy_commit; f.save = toy_save; f.restore = toy_restore;
    f.self = t;
    return f;
}
static std::string take(std::FILE* f) {
    std::fflush(f);
    long n = std::ftell(f);
    std::string s(static_cast<size_t>(n), '\0');
    std::rewind(f);
    if (n > 0 && std::fread(&s[0], 1, static_cast<size_t>(n), f) != static_cast<size_t>(n)) s.clear();
    std::rewind(f);
    if (ftruncate(fileno(f), 0) != 0) s.clear();
    return s;
}
static long size_of(std::FILE* f) { std::fflush(f); return std::ftell(f); }
static std::vector<std::string> split_lines(const std::string& s) {
    std::vector<std::string> v;
    std::istringstream is(s);
    std::string l;
    while (std::getline(is, l)) v.push_back(l);
    return v;
}
static bool starts(const std::string& s, const char* p) { return s.rfind(p, 0) == 0; }
static int faults_of(const sv::Step& s) {
#ifdef STRATA_FAM_STEP_FAULT
    return s.req_faults;
#else
    (void) s;
    return -1;
#endif
}
static int count_with(const std::vector<std::string>& l, const char* p) { int n = 0; for (const std::string& x : l) if (starts(x, p)) ++n; return n; }

struct Rig {
    Toy toy;
    strata_family fam;
    std::FILE* out;
    std::FILE* log;
    sv::Slots slots;
    sv::Commands cmd;
    sv::Step step;
    static sv::StepConfig mk(int ctx, int chunk) {
        sv::StepConfig c;
        c.vocab = kV; c.max_ctx = ctx; c.chunk = chunk; c.admit_min = 0; c.anti_loop = false;
        return c;
    }
    Rig(int n_slots, int ctx, int chunk)
        : fam(make_toy(&toy)), out(std::tmpfile()), log(std::tmpfile()), slots(n_slots, kSeed), cmd(slots, &fam, out, log, ctx), step(&fam, out, log, mk(ctx, chunk)) {
        step.cfg.stop_ids = {15};
    }
    ~Rig() { std::fclose(out); std::fclose(log); }
    int pass() { int sole = -1; int n = slots.count_active(&sole); return step.run_pass(slots, n); }
};
static strata_fam_slot_fault rec(int slot, int code, const char* why) { strata_fam_slot_fault r; r.slot = slot; r.code = code; r.why = why; return r; }

int main() {
    { const int sr[sm::kServeRowN] = {128, 67, 96, 32, 4, 24, 10, 64, 64}; sm::serve_rows_set(sr); }   // INT-17 merge (U-FAULT-CORE + U-ADAPT-CORE-2)
    /* ---- H1: one slot of 2 fails: the hooks, their order, the state of the slots ---- */
    {
        Rig r(2, 64, 8);
        std::vector<std::string> trail;
        long ending_size = -1, ended_size = -2;
        bool act_ending = false, act_ended = true;
        r.step.hooks.poisoned = [&](sv::Req& rq) { trail.push_back("poisoned " + std::to_string(rq.slot)); };
        r.toy.on_reset = [&](int slot) { trail.push_back("reset " + std::to_string(slot)); };
        r.step.hooks.req_ending = [&](sv::Req& rq, const char* why) { trail.push_back("ending " + std::to_string(rq.slot) + " " + why); act_ending = rq.active; ending_size = size_of(r.out); };
        r.step.hooks.req_ended = [&](sv::Req& rq, const char* why) { trail.push_back("ended " + std::to_string(rq.slot) + " " + why); act_ended = rq.active; ended_size = size_of(r.out); };
        CHECK(r.cmd.handle("BGEN 0 6 slot_read=1 1,2"));
        CHECK(r.cmd.handle("BGEN 1 6 slot_read=1 5,6"));
        take(r.out);
        trail.clear();
        r.toy.fault_at = 1;
        r.toy.recs = {rec(1, STRATA_FAM_FAULT_REQUEST, "lost read")};
        CHECK(r.pass() == 0);
        CHECK(faults_of(r.step) == 1);
        const std::vector<std::string> expect = {"poisoned 1", "reset 1", "ending 1 fault", "ended 1 fault"};
        CHECK(trail == expect);
        CHECK(act_ending && !act_ended);                 // req_ending sees the request active; req_ended sees it ended
        CHECK(ending_size == ended_size && ending_size == 0);   // both hooks run before the ERR line (the order rule: the line is the LAST write)
        const std::vector<std::string> l = split_lines(take(r.out));
        CHECK(count_with(l, "ERR ") == 1 && count_with(l, "BT 1 ") == 0 && count_with(l, "BDONE 1 ") == 0 && count_with(l, "DONE ") == 0);
        CHECK(!l.empty() && l[0] == "ERR request fault: slot 1: lost read");
        CHECK(count_with(l, "BT 0 3") == 1);             // the other slot goes on in the same pass
        CHECK(!r.slots[1].active && r.slots[1].cached_prefix.empty() && r.slots[1].prefill_pos == 0 && r.slots[1].generated == 0);
        CHECK(r.slots[0].active && r.slots[0].prefill_pos == 2 && r.slots[0].generated == 1 && r.slots[0].next_tok == 3);
        CHECK(r.step.last_slots().size() == 1 && r.step.last_slots()[0].slot == 0);   // after_pass never sees a failed slot
        CHECK(r.slots.count_active() == 1);
        // the next pass: slot 0 goes on, slot 1 stays free and takes a new request
        CHECK(r.cmd.handle("BGEN 1 6 slot_read=1 5,6"));
        take(r.out);
        CHECK(r.pass() == 0);
        const std::vector<std::string> l2 = split_lines(take(r.out));
        CHECK(count_with(l2, "BT 0 4") == 1 && count_with(l2, "BT 1 7") == 1 && count_with(l2, "ERR ") == 0);
    }
    /* ---- H2: one record breaks the contract (an unknown code): ends nothing, return 2 ---- */
    {
        Rig r(2, 64, 8);
        int n_ending = 0;
        r.step.hooks.req_ending = [&](sv::Req&, const char*) { ++n_ending; };
        CHECK(r.cmd.handle("BGEN 0 6 slot_read=1 1,2"));
        CHECK(r.cmd.handle("BGEN 1 6 slot_read=1 5,6"));
        take(r.out);
        r.toy.fault_at = 1;
        r.toy.recs = {rec(0, STRATA_FAM_FAULT_REQUEST, "a"), rec(1, 99, "b")};
        CHECK(r.pass() == 2);
        const std::vector<std::string> l = split_lines(take(r.out));
        CHECK(count_with(l, "ERR request fault") == 0 && count_with(l, "ERR fatal GPU error: family step: ") == 1);
        CHECK(n_ending == 0 && r.slots[0].active && r.slots[1].active && faults_of(r.step) == 0);   // the valid record 0 ended nothing: the check comes first
    }
    /* ---- H3: a record names a slot that is in range but has no row in the pass ---- */
    {
        Rig r(2, 64, 8);
        CHECK(r.cmd.handle("BGEN 0 6 slot_read=1 1,2"));
        take(r.out);
        r.toy.fault_at = 1;
        r.toy.recs = {rec(1, STRATA_FAM_FAULT_REQUEST, "x")};
        CHECK(r.pass() == 2);
        const std::vector<std::string> l = split_lines(take(r.out));
        CHECK(count_with(l, "ERR request fault") == 0 && count_with(l, "ERR fatal GPU error: family step: ") == 1 && r.slots[0].active);
    }
    /* ---- H4: no record (n_faults 0), and a record list that is NULL; a slot below 0 ---- */
    {
        Rig r(2, 64, 8);
        CHECK(r.cmd.handle("BGEN 0 6 slot_read=1 1,2"));
        take(r.out);
        r.toy.fault_at = 1;
        r.toy.recs = {rec(0, STRATA_FAM_FAULT_REQUEST, "x")};
        r.toy.n_faults_set = 0;
        CHECK(r.pass() == 2 && r.slots[0].active);
        r.toy.fault_at = 2;
        r.toy.recs = {rec(-1, STRATA_FAM_FAULT_REQUEST, "x")};
        r.toy.n_faults_set = -1;
        CHECK(r.pass() == 2 && r.slots[0].active);
        r.toy.fault_at = 3;
        r.toy.recs.clear();
        CHECK(r.pass() == 2 && r.slots[0].active);
    }
    /* ---- H5: two records for one slot: one ERR line, the first reason, the hooks one time ---- */
    {
        Rig r(2, 64, 8);
        int n_ending = 0;
        r.step.hooks.req_ending = [&](sv::Req&, const char*) { ++n_ending; };
        CHECK(r.cmd.handle("BGEN 0 6 slot_read=1 1,2"));
        take(r.out);
        r.toy.fault_at = 1;
        r.toy.recs = {rec(0, STRATA_FAM_FAULT_REQUEST, "first"), rec(0, STRATA_FAM_FAULT_REQUEST, "second")};
        CHECK(r.pass() == 0);
        const std::vector<std::string> l = split_lines(take(r.out));
        CHECK(l.size() == 1 && l[0] == "ERR request fault: slot 0: first" && n_ending == 1 && faults_of(r.step) == 1);
    }
    /* ---- H6: every slot of the pass fails: no sample, no entry in last_slots, the loop can go on ---- */
    {
        Rig r(2, 64, 8);
        CHECK(r.cmd.handle("BGEN 0 6 slot_read=1 1,2"));
        CHECK(r.cmd.handle("BGEN 1 6 slot_read=1 5,6"));
        take(r.out);
        r.toy.fault_at = 1;
        r.toy.recs = {rec(0, STRATA_FAM_FAULT_REQUEST, "a"), rec(1, STRATA_FAM_FAULT_REQUEST, "b")};
        r.toy.null_logits = true;   // nothing to give: the rows of the failed slots are not read
        CHECK(r.pass() == 0);
        const std::vector<std::string> l = split_lines(take(r.out));
        CHECK(l.size() == 2 && l[0] == "ERR request fault: slot 0: a" && l[1] == "ERR request fault: slot 1: b");
        CHECK(r.step.last_slots().empty() && r.slots.count_active() == 0 && faults_of(r.step) == 2);
    }
    /* ---- H7: the text of the family: a control character is a space; no text = "no reason" ---- */
    {
        Rig r(2, 64, 8);
        CHECK(r.cmd.handle("BGEN 0 6 slot_read=1 1,2"));
        CHECK(r.cmd.handle("BGEN 1 6 slot_read=1 5,6"));
        take(r.out);
        r.toy.fault_at = 1;
        r.toy.recs = {rec(0, STRATA_FAM_FAULT_REQUEST, "a\nDONE 0 0\rb\tc"), rec(1, STRATA_FAM_FAULT_REQUEST, nullptr)};
        CHECK(r.pass() == 0);
        const std::vector<std::string> l = split_lines(take(r.out));
        CHECK(l.size() == 2 && l[0] == "ERR request fault: slot 0: a DONE 0 0 b c" && l[1] == "ERR request fault: slot 1: no reason");
    }
    /* ---- H8: a fault in the middle of a read: no read progress is counted; the slot takes a new request ---- */
    {
        Rig r(1, 64, 2);
        CHECK(r.cmd.handle("BGEN 0 6 slot_read=1 1,2,3,4,5"));
        take(r.out);
        CHECK(r.pass() == 0);                                  // rows 1,2 are read
        CHECK(r.slots[0].prefill_pos == 2 && r.slots[0].cached_prefix.size() == 2);
        r.toy.fault_at = r.toy.calls + 1;
        r.toy.recs = {rec(0, STRATA_FAM_FAULT_REQUEST, "lost")};
        CHECK(r.pass() == 0);
        CHECK(!r.slots[0].active && r.slots[0].prefill_pos == 2 && r.slots[0].cached_prefix.empty());
        take(r.out);
        CHECK(r.cmd.handle("BGEN 0 3 slot_read=1 7,8"));
        take(r.out);
        CHECK(r.pass() == 0);
        const std::vector<std::string> l = split_lines(take(r.out));
        CHECK(count_with(l, "BT 0 9") == 1 && count_with(l, "ERR ") == 0);
    }
    if (g_fail != 0) { std::printf("hooks_test: %d check(s) failed\n", g_fail); return 1; }
    std::printf("hooks_test: all checks passed\n");
    return 0;
}
HCPP
if g++ $F -I "$E/src/one/core" -I "$E/include" "$O/hooks_test.cpp" -o "$O/hooks_test" > "$O/hooks_build.txt" 2>&1; then
    "$O/hooks_test" > "$O/hooks_out.txt" 2>&1 || bad "HOOKS: $(grep '^FAIL' "$O/hooks_out.txt" | head -6 | tr '\n' ';')"
else
    bad "HOOKS: the build of the in-process test failed: $(grep 'error' "$O/hooks_build.txt" | head -4 | tr '\n' ';')"
fi
case_end HOOKS

if [ "$FAILS" = 0 ]; then echo "PASS FAULT-CORE"; exit 0; fi
echo "FAIL FAULT-CORE: $FAILS check(s) failed"
exit 1
