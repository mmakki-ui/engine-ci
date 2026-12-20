#!/bin/bash
# MAIN.sh - E2 unit MAIN: host test of engine/src/one/one_main.cpp, the ONE main of the one engine. ASD-STE100.
# Design: desk/qwen4/plan/e1/ONE-PAGE-CORE-DESIGN.md section 6 row MAIN. Needs g++ only (no CUDA, no model, no box).
# Done-test of the design: the build with the test family answers --check with a STATE line and exit 0.
# What it does: it builds one_main.cpp with the test family (tests/one/e2/toy_family.hpp: ONE family, the 3 symbols of the build), makes the 4 data files of the core in a
# scratch folder, and runs the binary. Checks: (1) --check = STATE line, exit 0; (2) each required row removed = exit 2 and the NAME of the row; the row of the family too;
# (3) a bad row value = exit 2 and the row name; (4) the serve run: the lines READY, T, DONE of the toy family on a GEN line, with the real core loop, block table and admit;
# (5) a request that the pool room cannot hold = one ERR line capacity_refused, then a small request runs; (6) the source rules: no getenv, the 2 hooks of the drafter are set
# together, 3 symbols only, no registry, the order of kv_table and Slots::open.
# It prints PASS MAIN and exits 0, or it prints the failed check and exits 1. Run from any folder in WSL or Linux.
# ONE_MAIN_SRC (default src/one/one_main.cpp): the file under test; a path that does not exist gives the failing-first run.
set -e
D=$(cd "$(dirname "$0")" && pwd)
S=$(cd "$D/../../.." && pwd)            # the engine folder
SRC=${ONE_MAIN_SRC:-$S/src/one/one_main.cpp}
O=${TMPDIR:-/tmp}/one_main_test.$$
mkdir -p "$O"; trap 'rm -rf "$O"' EXIT
F="-std=c++17 -Wall -Wextra -Werror -pthread"
fail() { echo "FAIL MAIN: $*"; exit 1; }

[ -f "$SRC" ] || fail "$SRC does not exist"

# 1 the build: the unit and the test family (the family file is a header: one wrapper TU)
cat > "$O/toy_tu.cpp" <<'CPP'
// ID3 U-MAIN: the family file is test code that the unit may not change. This unit sets the name of its one family symbol aside and wraps it (TOY_NOPAGE, TOY_READEND, TOY_RESIDENT below).
#define strata_one_family toy_strata_one_family_base
#include "toy_family.hpp"
#undef strata_one_family
#include "strata/core/vmm.hpp"
namespace {
typedef int (*serve_bind_fn)(strata_family*, void*, void*, char*, size_t);
serve_bind_fn g_base_bind = nullptr;
// The 2 hooks that a family may set in serve_bind (RULING-ID3-UNITS section 4.1 item 1): read_end prints one line for each call; resident = the slots of the list TOY_RESIDENT (for example "1" or "0,2").
int deco_bind(strata_family* f, void* keep, void* draft, char* why, size_t nwhy) {
    if (g_base_bind != nullptr) { const int rc = g_base_bind(f, keep, draft, why, nwhy); if (rc != 0) return rc; }
    strata::one::serve::Draft* d = static_cast<strata::one::serve::Draft*>(draft);
    if (std::getenv("TOY_READEND") != nullptr) d->hooks.read_end = [](int slot, int end) { std::printf("TOYREADEND %d %d\n", slot, end); std::fflush(stdout); };
    if (const char* r = std::getenv("TOY_RESIDENT")) {
        std::string list = std::string(",") + r + ",";
        d->hooks.resident = [list](int slot) { return list.find("," + std::to_string(slot) + ",") != std::string::npos; };
    }
    return 0;
}
}  // namespace
strata_family* strata_one_family(void) {
    strata_family* f = toy_strata_one_family_base();
    if (std::getenv("TOY_NOPAGE") != nullptr) f->kv_pos_bytes = nullptr;   // the form of Inkling2: no paged KV (ink_one_port.h:20)
    if (std::getenv("TOY_READEND") != nullptr || std::getenv("TOY_RESIDENT") != nullptr) { g_base_bind = f->serve_bind; f->serve_bind = deco_bind; }
    return f;
}
// A host build has no card: the virtual memory calls that VmmPool needs link here and say "not available" (the toy family has no experts, so no pool is made).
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
g++ $F -I "$S/src/one" -I "$S/src" -I "$S/include" -I "$D" "$SRC" "$O/toy_tu.cpp" -o "$O/one_main_toy" || fail "the build of one_main with the test family"

# 2 the 4 data files of the core (the form of tests/one/dyn_reserve_test.cpp: kDynPair, kDynModel, kDynPc)
mk() {   # $1 = folder; $2 = a key to remove from the model facts and the pair file ("" = none); $3 = a "key value" line to add to the model facts
    mkdir -p "$1"
    printf 'FORM|one-profile-1\nFAMILY|dense|m.num_hidden_layers>0\n' > "$1/profile.txt"
    printf 'pc.gpu.vram_mib 16000\ngpu.alloc_gran_mib 8\ngpu.reserve_boot_mib 64\n' > "$1/pc.txt"
    printf 'reserve.base_mib 88\nreserve.slot_mib 160\nreserve.graph_cap_slots 2\nreserve.ctx_base_tok 32768\nreserve.ctx_step_mib 0\nreserve.swap_guard_mib 16\nmax_slots 2\nserve.max_ctx 256\nserve.seed 42\nkv.align_tokens 16\nkv_fmt_min_ctx 100000\n' > "$1/pair.txt"
    # F1 (E34-WAVE2-r1-opus section 2.3): MAIN requires the 7 serve rows; the test pair file carries them (the values of the data files, E34-FIX)
    printf 'pair.serve.top_k_cap 128\npair.serve.finite_stride 67\npair.serve.loop_min_len 96\npair.serve.loop_max_period 32\npair.serve.loop_short_period 4\npair.serve.loop_short_reps 24\npair.serve.loop_long_reps 10\npair.serve.top_k_default 64\npair.serve.last_n_default 64\n' >> "$1/pair.txt"
    printf 'arch toy\nnum_hidden_layers 4\nhidden_size 8\nvocab 16\neos_token_id 9\ntoy.width 3\nreserve.m_forest_cap 8\nreserve.t1_stage_mib 33\nreserve.kv_move_visit_kb 3.0\nreserve.drafter_slot_mib 0\nreserve.drafter_kv_step_mib 0\n' > "$1/facts.txt"
    if [ -n "$2" ]; then
        grep -v "^$2 " "$1/facts.txt" > "$1/f.tmp" || true; mv "$1/f.tmp" "$1/facts.txt"
        grep -v "^$2 " "$1/pair.txt" > "$1/p.tmp" || true; mv "$1/p.tmp" "$1/pair.txt"
    fi
    if [ -n "$3" ]; then echo "$3" >> "$1/facts.txt"; fi
}
run() {   # $1 = folder; the rest = the arguments; stdin = the lines. Sets RC, OUT, ERR.
    local dir=$1; shift
    RC=0
    env -i STRATA_ONE_PROFILE="$dir/profile.txt" STRATA_ONE_PC="$dir/pc.txt" STRATA_ONE_PAIR="$dir/pair.txt" TOY_ROOM_B="${TOY_ROOM_B:-}" TOY_SAVE="${TOY_SAVE:-}" TOY_V="${TOY_V:-}" TOY_BIND="${TOY_BIND:-}" TOY_SER="${TOY_SER:-}" TOY_ADOPT="${TOY_ADOPT:-}" ${TOY_FUSED:+TOY_FUSED=$TOY_FUSED} ${TOY_FUSED_FOREST:+TOY_FUSED_FOREST=$TOY_FUSED_FOREST} ${TOY_NOPAGE:+TOY_NOPAGE=$TOY_NOPAGE} ${TOY_READEND:+TOY_READEND=$TOY_READEND} ${TOY_RESIDENT:+TOY_RESIDENT=$TOY_RESIDENT} ${TOY_WORK:+TOY_WORK=$TOY_WORK} ${TOY_FAIL_STEP:+TOY_FAIL_STEP=$TOY_FAIL_STEP} ${STRATA_ONE_DRAFTER:+STRATA_ONE_DRAFTER=$STRATA_ONE_DRAFTER} ${RUN_WRAP:-} "$O/one_main_toy" --model "$dir/m.bin" --model-facts "$dir/facts.txt" "$@" > "$dir/out.txt" 2> "$dir/err.txt" || RC=$?
    OUT=$(cat "$dir/out.txt"); ERR=$(cat "$dir/err.txt")
}
has() { case "$1" in *"$2"*) return 0;; esac; return 1; }

# 3 --check: a STATE line and exit 0
mk "$O/a" "" ""
run "$O/a" --check < /dev/null
[ "$RC" = 0 ] || fail "--check exit $RC: $ERR"
has "$OUT" "[one-core] STATE" || fail "--check printed no STATE line: $OUT"
has "$OUT" '"main"' || fail "the STATE line has no group main: $OUT"
has "$OUT" "strata-one --check: ok" || fail "--check printed no ok line: $OUT"
# 3b U1 MAIN-CALL (RULING-GENERATE-ILOOP 2.3): the ONE main is a function strata_one_main(argc, argv). A second translation unit with its own main and -DSTRATA_ONE_NO_MAIN calls it
# with the arguments of the test family and gets the SAME STATE line and the same exit code as the normal build.
STATE_A=$(printf '%s\n' "$OUT" | grep '^\[one-core\] STATE')
[ -n "$STATE_A" ] || fail "the normal --check run gave no STATE line to compare: $OUT"
cat > "$O/drv_tu.cpp" <<'CPP'
// The caller of the one main: its own main, then strata_one_main with the arguments of the test family (argv[1] = the model facts file).
#include <cstdio>
int strata_one_main(int argc, char** argv);
int main(int, char** argv) {
    char a0[] = "drv", a1[] = "--model", a2[] = "x", a3[] = "--model-facts", a5[] = "--check";
    char* args[] = {a0, a1, a2, a3, argv[1], a5, nullptr};
    std::fprintf(stdout, "[drv] own main\n");
    return strata_one_main(6, args);
}
CPP
g++ $F -DSTRATA_ONE_NO_MAIN -I "$S/src/one" -I "$S/src" -I "$S/include" -I "$D" "$SRC" "$O/toy_tu.cpp" "$O/drv_tu.cpp" -o "$O/one_main_drv" || fail "U1: the build of one_main with -DSTRATA_ONE_NO_MAIN and a second main (strata_one_main must be a function with external linkage, and the unit must hold no main)"
RC=0; env -i STRATA_ONE_PROFILE="$O/a/profile.txt" STRATA_ONE_PC="$O/a/pc.txt" STRATA_ONE_PAIR="$O/a/pair.txt" "$O/one_main_drv" "$O/a/facts.txt" > "$O/a/drv_out.txt" 2> "$O/a/drv_err.txt" || RC=$?
[ "$RC" = 0 ] || fail "U1: strata_one_main --check exit $RC: $(cat "$O/a/drv_err.txt")"
grep -q '^\[drv\] own main$' "$O/a/drv_out.txt" || fail "U1: the second main did not run (no [drv] line): $(cat "$O/a/drv_out.txt")"
STATE_B=$(grep '^\[one-core\] STATE' "$O/a/drv_out.txt")
[ "$STATE_B" = "$STATE_A" ] || fail "U1: the STATE line of strata_one_main differs from the normal build: [$STATE_B] against [$STATE_A]"
# the unit holds the function one time and the one-line main behind the switch
[ "$(grep -c '^int strata_one_main(int argc, char\*\* argv) {' "$SRC")" = 1 ] || fail "U1: one_main.cpp must define int strata_one_main(int argc, char** argv) one time"
[ "$(grep -c '^int main(int argc, char\*\* argv) { return strata_one_main(argc, argv); }$' "$SRC")" = 1 ] || fail "U1: one_main.cpp must hold the one-line main that calls strata_one_main"
grep -B1 '^int main(int argc, char\*\* argv) { return strata_one_main' "$SRC" | grep -q '^#ifndef STRATA_ONE_NO_MAIN$' || fail "U1: the one-line main must stand behind #ifndef STRATA_ONE_NO_MAIN"
for kv in '"max_slots":"2"' '"max_ctx":"256"' '"chunk":"8"' '"vocab":"16"' '"stop_ids":"1"' '"paged":"1"' '"kv_pos_b":"1024"' '"state_slot_b":"64"' '"image_b":"64"'; do
    has "$OUT" "$kv" || fail "the STATE line lacks $kv: $OUT"
done
# the flags win over the rows; the chunk switch wins over the row m.reserve.m_forest_cap
RC=0; env -i STRATA_ONE_PROFILE="$O/a/profile.txt" STRATA_ONE_PC="$O/a/pc.txt" STRATA_ONE_PAIR="$O/a/pair.txt" STRATA_ONE_READ_CHUNK=5 "$O/one_main_toy" --model x --model-facts "$O/a/facts.txt" --max-slots 3 --max-context 100 --check > "$O/a/o2.txt" 2>&1 || RC=$?
if [ "$RC" != 0 ] || ! grep -q '"max_slots":"3"' "$O/a/o2.txt" || ! grep -q '"max_ctx":"100"' "$O/a/o2.txt" || ! grep -q '"chunk":"5"' "$O/a/o2.txt"; then fail "the flags and STRATA_ONE_READ_CHUNK do not win over the rows: $(cat "$O/a/o2.txt")"; fi
RC=0; env -i STRATA_ONE_PROFILE="$O/a/profile.txt" STRATA_ONE_PC="$O/a/pc.txt" STRATA_ONE_PAIR="$O/a/pair.txt" STRATA_ONE_READ_CHUNK=abc "$O/one_main_toy" --model x --model-facts "$O/a/facts.txt" --check > "$O/a/o3.txt" 2>&1 || RC=$?
if [ "$RC" != 2 ] || ! grep -q 'STRATA_ONE_READ_CHUNK=abc' "$O/a/o3.txt"; then fail "a bad STRATA_ONE_READ_CHUNK must exit 2 and name the switch (rc $RC)"; fi

# 3c U6 ILOOP-FINDINGS 2.2 and 3.2 (finding 4: the read chunk is a pair row; finding 5: the INFO line has 2 pairs, chunk and drafting).
# Order of the read chunk: the switch STRATA_ONE_READ_CHUNK, else the optional row pair.serve.read_chunk (1 .. 1048576), else the row m.reserve.m_forest_cap (the parent).
# (a) no row = the STATE line of the parent (the chunk of m.reserve.m_forest_cap, 8 here); a row with the same value gives the SAME STATE line.
STATE_NOROW=$STATE_A
mk "$O/rc0" "" ""; printf 'pair.serve.read_chunk 8\n' >> "$O/rc0/pair.txt"
run "$O/rc0" --check < /dev/null
[ "$RC" = 0 ] || fail "U6: the row pair.serve.read_chunk 8: --check exit $RC: $ERR"
[ "$(printf '%s\n' "$OUT" | grep '^\[one-core\] STATE')" = "$STATE_NOROW" ] || fail "U6: the row pair.serve.read_chunk 8 (= m.reserve.m_forest_cap) must give the STATE line of the run with no row"
# (b) the row gives the chunk when the switch is not set
mk "$O/rc1" "" ""; printf 'pair.serve.read_chunk 300\n' >> "$O/rc1/pair.txt"
run "$O/rc1" --check < /dev/null
[ "$RC" = 0 ] || fail "U6: the row pair.serve.read_chunk 300: --check exit $RC: $ERR"
has "$OUT" '"chunk":"300"' || fail "U6: the row pair.serve.read_chunk 300 must give \"chunk\":\"300\" in the STATE line (and not the 8 of m.reserve.m_forest_cap): $OUT"
# (c) the switch wins over the row
RC=0; env -i STRATA_ONE_PROFILE="$O/rc1/profile.txt" STRATA_ONE_PC="$O/rc1/pc.txt" STRATA_ONE_PAIR="$O/rc1/pair.txt" STRATA_ONE_READ_CHUNK=5 "$O/one_main_toy" --model x --model-facts "$O/rc1/facts.txt" --check > "$O/rc1/o2.txt" 2>&1 || RC=$?
if [ "$RC" != 0 ] || ! grep -q '"chunk":"5"' "$O/rc1/o2.txt"; then fail "U6: the switch STRATA_ONE_READ_CHUNK=5 must win over the row pair.serve.read_chunk 300: rc $RC $(cat "$O/rc1/o2.txt")"; fi
# (d) a bad row value is a fault with the NAME of the row: 0, a negative number, text, a number above 1048576
for bad in 0 -3 abc 12x 2000000; do
    mk "$O/rcb" "" ""; printf 'pair.serve.read_chunk %s\n' "$bad" >> "$O/rcb/pair.txt"
    run "$O/rcb" --check < /dev/null
    if [ "$RC" != 2 ] || ! has "$ERR" "[one-fault]" || ! has "$ERR" "pair.serve.read_chunk" || has "$OUT" "STATE"; then fail "U6: the row pair.serve.read_chunk $bad must exit 2 and name the row, with no STATE line: rc $RC $ERR $OUT"; fi
done
# (e) the INFO line of the serve run: engine, family, slots, chunk, drafting (no drafter switch = off), and (HS-2) batch_slots, slot_read and stop_ids (the facts that the front reads). The old 15-field text is not copied (one dialect for each model).
mk "$O/inf" "" ""; printf 'pair.serve.read_chunk 300\n' >> "$O/inf/pair.txt"; printf 'QUIT\n' > "$O/inf/in.txt"
run "$O/inf" < "$O/inf/in.txt"
[ "$RC" = 0 ] || fail "U6: the INFO run exit $RC: $OUT $ERR"
[ "$(printf '%s\n' "$OUT" | grep '^INFO ')" = "INFO engine=one family=toy slots=2 chunk=300 drafting=off batch_slots=2 slot_read=1 stop_ids=9" ] || fail "U6: the INFO line must be 'INFO engine=one family=toy slots=2 chunk=300 drafting=off batch_slots=2 slot_read=1 stop_ids=9': $OUT"
run "$O/a" < "$O/inf/in.txt"
[ "$(printf '%s\n' "$OUT" | grep '^INFO ')" = "INFO engine=one family=toy slots=2 chunk=8 drafting=off batch_slots=2 slot_read=1 stop_ids=9" ] || fail "U6: with no row the INFO line must hold chunk=8: $OUT"

# (f) optional row pair.serve.read_slot_rows (MS-CORE X.2): absent = off (same STATE_NOROW); present = in STATE; bad value = exit 2 naming the row
mk "$O/rsr" "" ""; printf 'pair.serve.read_chunk 32\npair.serve.read_slot_rows 8\n' >> "$O/rsr/pair.txt"
run "$O/rsr" --check < /dev/null
[ "$RC" = 0 ] || fail "MS-CORE: pair.serve.read_slot_rows 8: --check exit $RC: $ERR"
has "$OUT" '"chunk":"32"' && has "$OUT" '"read_slot_rows":"8"' || fail "MS-CORE: STATE must hold chunk=32 and read_slot_rows=8: $OUT"
for bad in 0 -2 abc 2000000; do
    mk "$O/rsrb" "" ""; printf 'pair.serve.read_slot_rows %s\n' "$bad" >> "$O/rsrb/pair.txt"
    run "$O/rsrb" --check < /dev/null
    if [ "$RC" != 2 ] || ! has "$ERR" "[one-fault]" || ! has "$ERR" "pair.serve.read_slot_rows" || has "$OUT" "STATE"; then fail "MS-CORE: bad pair.serve.read_slot_rows $bad must exit 2 and name row: rc $RC $ERR $OUT"; fi
done

# 4 each required row removed: exit 2 and the NAME of the row (MAIN rows, the row of the family, the rows of the slots)
for row in m.vocab m.hidden_size m.eos_token_id m.reserve.m_forest_cap pair.serve.seed pair.kv.align_tokens m.toy.width pair.max_slots pair.serve.max_ctx; do
    key=${row#m.}; key=${key#pair.}
    mk "$O/r_$row" "$key" ""
    run "$O/r_$row" --check < /dev/null
    [ "$RC" = 2 ] || fail "row $row removed: exit $RC, not 2: $OUT $ERR"
    has "$ERR" "[one-fault]" || fail "row $row removed: no [one-fault] line: $ERR"
    has "$ERR" "$row" || fail "row $row removed: the fault line does not name the row: $ERR"
    if has "$OUT" "STATE"; then fail "row $row removed: a STATE line was printed"; fi
done
# 5 a bad value: exit 2 and the row name
mk "$O/b" "" ""; sed -i 's/^vocab 16/vocab abc/' "$O/b/facts.txt"
run "$O/b" --check < /dev/null
if [ "$RC" != 2 ] || ! has "$ERR" "m.vocab"; then fail "m.vocab=abc: exit $RC, $ERR"; fi
mk "$O/b2" "" ""; sed -i 's/^serve.seed 42/serve.seed 0/' "$O/b2/pair.txt"
run "$O/b2" --check < /dev/null
if [ "$RC" != 2 ] || ! has "$ERR" "pair.serve.seed"; then fail "pair.serve.seed=0: exit $RC, $ERR"; fi
# 5b R1 (E34-WAVE2-r1-opus 4.3): the row m.vocab_unpadded, when it is there, is the width of ONE logits row (StepConfig::vocab); it must not be above m.vocab
mk "$O/u" "" "vocab_unpadded 12"
run "$O/u" --check < /dev/null
[ "$RC" = 0 ] || fail "m.vocab_unpadded 12: --check exit $RC: $ERR"
has "$OUT" '"vocab":"12"' || fail "m.vocab_unpadded 12 is not the width of the logits row (the STATE line must hold \"vocab\":\"12\"): $OUT"
# W2: a serve run where the rows are 12 floats wide and m.vocab is 16: two slots in one batch; a core that reads the rows at the width 16 reads the row of slot 1 at the wrong place
printf 'BGEN 0 2 slot_read=1 3\nBGEN 1 2 slot_read=1 4\nQUIT\n' > "$O/u/in2.txt"
TOY_V=12 run "$O/u" < "$O/u/in2.txt"
[ "$RC" = 0 ] || fail "the unpadded run exit $RC: $OUT $ERR"
for t in "BT 0 4" "BT 0 5" "BT 1 5" "BT 1 6"; do has "$OUT" "$t" || fail "W2: rows of 12 floats with m.vocab 16: no line '$t' (the core read the rows at the width of m.vocab?): $OUT"; done
mk "$O/u2" "" "vocab_unpadded 17"
run "$O/u2" --check < /dev/null
if [ "$RC" != 2 ] || ! has "$ERR" "m.vocab_unpadded"; then fail "m.vocab_unpadded 17 above m.vocab 16: exit $RC must be 2 and name the row: $ERR"; fi
mk "$O/u3" "" "vocab_unpadded 0"
run "$O/u3" --check < /dev/null
if [ "$RC" != 2 ] || ! has "$ERR" "m.vocab_unpadded"; then fail "m.vocab_unpadded 0: exit $RC must be 2 and name the row: $ERR"; fi
mk "$O/u4" "" "vocab_unpadded 16"
run "$O/u4" --check < /dev/null
[ "$RC" = 0 ] || fail "m.vocab_unpadded equal to m.vocab must pass: exit $RC: $ERR"
# 5c F1 (E34-WAVE2-r1-opus 2.3): the serve rows are required. A pair file with none of them is a fault (exit 2, the name of the first row), not a start on a fallback file
mk "$O/nf" "" ""; grep -v '^pair\.serve\.\(top_k_cap\|finite_stride\|loop_\|top_k_default\|last_n_default\)' "$O/nf/pair.txt" > "$O/nf/p.tmp"; mv "$O/nf/p.tmp" "$O/nf/pair.txt"
run "$O/nf" --check < /dev/null
if [ "$RC" != 2 ] || ! has "$ERR" "pair.serve.top_k_cap" || has "$OUT" "STATE"; then fail "no serve row: exit $RC must be 2 and name pair.serve.top_k_cap, no STATE line: $OUT $ERR"; fi
# no model, no facts file: exit 2
RC=0; "$O/one_main_toy" > /dev/null 2>&1 || RC=$?; [ "$RC" = 2 ] || fail "no argument: exit $RC, not 2"
run "$O/a" --nonsense < /dev/null
if [ "$RC" != 2 ] || ! has "$ERR" "unknown argument --nonsense"; then fail "an unknown argument must exit 2"; fi

# 6 the serve run: GEN with the toy family: the next token of the toy is token + 1; the end token is 9
mk "$O/s" "" ""
printf 'GEN 6 5,6\nQUIT\n' > "$O/s/in.txt"
run "$O/s" < "$O/s/in.txt"
[ "$RC" = 0 ] || fail "the serve run exit $RC: $OUT $ERR"
has "$OUT" "READY 256" || fail "no READY line: $OUT"
for t in "T 7" "T 8" "T 9"; do has "$OUT" "$t" || fail "the serve run gave no line '$t': $OUT"; done
has "$OUT" "DONE" || fail "the serve run gave no DONE line: $OUT"
has "$OUT" "stop" || fail "the end token 9 did not stop the request (reason stop): $OUT"
if has "$OUT" "T 10"; then fail "a token after the end token: $OUT"; fi
last=$(printf '%s\n' "$OUT" | grep -v '^\[one-core\]' | tail -1); has "$last" "DONE" || fail "DONE must be the last protocol line: $last"
has "$ERR" "STATE" || fail "no STATE line at the end of the run: $ERR"
has "$ERR" '"kv_blocks":"1"' || fail "the block table holds no block after the run (Step::mem not set?): $ERR"
has "$ERR" '"kv_used_b":"16384"' || fail "the bytes of the block table are not one block of 16 positions of 1024 bytes: $ERR"
# 6a Q4-ONE-RUN: the client does not close the input after QUIT (the card driver of 14 Dec): the program ends. When the reader thread waits in getline after QUIT, it holds the stdin lock and exit() waits for it.
RUN_WRAP="timeout 5" run "$O/s" < <(printf 'GEN 6 5,6\nQUIT\n'; sleep 8)
[ "$RC" = 0 ] || fail "QUIT with an input that stays open: exit $RC (124 = the program did not end in 5 s): $ERR"
has "$OUT" "DONE" || fail "QUIT with an input that stays open: no DONE line: $OUT"
# 6b Q4FIX2 (review S-1): an exit with no QUIT and an open input. The step of the toy family fails (fatal: the loop returns 1) and the client keeps the input open. The reader thread must
# not hold the stdin lock of the C library, else exit() waits for it and the program does not end.
TOY_FAIL_STEP=1 RUN_WRAP="timeout 5" run "$O/s" < <(printf 'GEN 6 5,6\n'; sleep 8)
[ "$RC" = 1 ] || fail "a fatal step with an input that stays open: exit $RC, expected 1 (124 = the program did not end in 5 s): $ERR"
# 6c Q4FIX2 (review S-3): a real read error of the input is not a silent end: one log line. The input here is a folder (read() gives EISDIR).
RUN_WRAP="timeout 5" run "$O/s" < "$O"
[ "$RC" = 0 ] || fail "an input that cannot be read: exit $RC: $ERR"
has "$ERR" "read of the input failed" || fail "an input that cannot be read: no log line: $ERR"
# 7 two slots: BGEN with slot_read: each slot gets its tokens (the token of slot s: the prompt token + 1)
printf 'BGEN 0 2 slot_read=1 3\nBGEN 1 2 slot_read=1 4\nQUIT\n' > "$O/s/in2.txt"
run "$O/s" < "$O/s/in2.txt"
[ "$RC" = 0 ] || fail "the two slot run exit $RC: $OUT $ERR"
for t in "BT 0 4" "BT 0 5" "BT 1 5" "BT 1 6"; do has "$OUT" "$t" || fail "the two slot run gave no line '$t': $OUT"; done
# 7a U13 CORE-SER (RULING-L-DPSSER.md section 3): the serial slice of the plan hook (SchedPlan) and its 2 optional rows pair.sched.ser and pair.sched.ser_slice.
# The toy with TOY_SER=1 refuses as the card backend does (ink_cuda_backend.cu:1254-1255: a step with 2 sessions; a step for a slot that is not the bound slot). Its bind hook (set by serve_bind) moves the bound slot and prints TOYSER bind <slot>.
# Without the slice the toy run with 2 sessions ends with the card refusal text (the failing-first of the unit): the part (b) below.
sched_state() { printf '%s\n' "$ERR" | grep '^\[one-core\] STATE' | tail -1 | grep -o '"sched":{[^}]*}'; }
binds() { printf '%s\n' "$OUT" | grep '^TOYSER bind' | sed 's/^TOYSER bind //' | tr '\n' ' '; }
slot_lines() { printf '%s\n' "$OUT" | grep "^BT $1 \|^BDONE $1 " | sed 's/^\(BDONE [0-9]* [0-9]* [a-z]*\) .*/\1/'; }   # the token lines and the end line of one slot (the times of the BDONE line are cut)
mk "$O/sr" "" ""; printf 'pair.sched.ser 1\npair.sched.ser_slice 0\n' >> "$O/sr/pair.txt"
printf 'BGEN 0 3 slot_read=1 3\nBGEN 1 3 slot_read=1 4\nQUIT\n' > "$O/sr/in.txt"
# (a) the reference: a toy that takes 2 sessions in one step, no rows = the parent loop; its STATE line has no group sched
run "$O/s" < "$O/sr/in.txt"
[ "$RC" = 0 ] || fail "U13: the reference run (no rows) exit $RC: $OUT $ERR"
REF0=$(slot_lines 0); REF1=$(slot_lines 1)
[ -n "$REF0" ] && [ -n "$REF1" ] || fail "U13: the reference run gave no token lines: $OUT"
if has "$ERR" '"sched"'; then fail "U13: no row pair.sched.ser: the STATE line must hold no group sched: $ERR"; fi
if has "$OUT" "TOYSER"; then fail "U13: the reference run used a bind: $OUT"; fi
# (b) no rows and a toy that refuses 2 sessions: the card refusal text and ERR fatal (this is what the parent loop does on the card form)
TOY_SER=1 run "$O/s" < "$O/sr/in.txt"
if [ "$RC" != 1 ] || ! has "$OUT" "ERR fatal GPU error: family step failed" || ! has "$ERR" "DPS-SER v2: a step with two sessions"; then fail "U13: no rows + a toy that refuses 2 sessions must give rc 1, the ERR line and the card refusal text: rc $RC $OUT $ERR"; fi
# (c) the rows ON, the same refusing toy: serial slices (one lead, the others parked), the lead order of the old loop, the same tokens of each slot as the reference
TOY_SER=1 run "$O/sr" < "$O/sr/in.txt"
if [ "$RC" != 0 ] || has "$OUT" "ERR"; then fail "U13: rows ON + a toy that refuses 2 sessions: rc $RC (the loop must run one session in a step; the toy refused: $(printf '%s\n' "$ERR" | grep 'DPS-SER' | head -1)): $OUT"; fi
[ "$(binds)" = "0 0 0 1 1 1 " ] || fail "U13: the bind order must be slot 0 for each step of the request 0, then slot 1 (slice 0), got '$(binds)'"
[ "$(slot_lines 0)" = "$REF0" ] || fail "U13: the tokens of slot 0 differ from the run of a family that takes 2 sessions: [$(slot_lines 0)] against [$REF0]"
[ "$(slot_lines 1)" = "$REF1" ] || fail "U13: the tokens of slot 1 differ from the run of a family that takes 2 sessions: [$(slot_lines 1)] against [$REF1]"
[ "$(printf '%s\n' "$OUT" | grep -c '^BDONE')" = 2 ] || fail "U13: the run must end 2 requests with BDONE: $OUT"
[ "$(sched_state)" = '"sched":{"via":"one","ser":"1","steps":"6","slices":"2","parked":"3"}' ] || fail "U13: the STATE group sched is wrong (ser 1, steps 6, slices 2, parked 3): $(sched_state)"
# (d) a slice of 2 steps: 0 0 1 1 0 1 (the lead goes on to the next active slot in slot order, as ink_serve.h:1094-1098)
mk "$O/sr2" "" ""; printf 'pair.sched.ser 1\npair.sched.ser_slice 2\n' >> "$O/sr2/pair.txt"
TOY_SER=1 run "$O/sr2" < "$O/sr/in.txt"
[ "$RC" = 0 ] || fail "U13: the slice 2 run exit $RC: $OUT $ERR"
[ "$(binds)" = "0 0 1 1 0 1 " ] || fail "U13: the slice 2 bind order must be '0 0 1 1 0 1', got '$(binds)'"
[ "$(slot_lines 0)" = "$REF0" ] && [ "$(slot_lines 1)" = "$REF1" ] || fail "U13: the slice 2 tokens differ from the reference: $OUT"
has "$(sched_state)" '"slices":"4"' || fail "U13: the slice 2 run must count 4 slices (0, 1, 0, 1): $(sched_state)"
# (e) 3 slots, slice 0: 0 0 0 1 1 1 2 2 2
printf 'BGEN 0 3 slot_read=1 3\nBGEN 1 3 slot_read=1 4\nBGEN 2 3 slot_read=1 5\nQUIT\n' > "$O/sr/in3.txt"
TOY_SER=1 run "$O/sr" --max-slots 3 < "$O/sr/in3.txt"
[ "$RC" = 0 ] || fail "U13: the 3 slot run exit $RC: $OUT $ERR"
[ "$(binds)" = "0 0 0 1 1 1 2 2 2 " ] || fail "U13: the 3 slot bind order must be '0 0 0 1 1 1 2 2 2', got '$(binds)'"
has "$(sched_state)" '"steps":"9","slices":"3","parked":"9"' || fail "U13: the 3 slot STATE group (steps 9, slices 3, parked 9; parked = 2+2+2+1+1+1): $(sched_state)"
# (f) the row ser 0 (written, off): the group is there with zeros, no bind call, the tokens of the reference (the bind hook is set, but no step uses it)
mk "$O/sr0" "" ""; printf 'pair.sched.ser 0\n' >> "$O/sr0/pair.txt"
TOY_SER=3 run "$O/sr0" < "$O/sr/in.txt"
[ "$RC" = 0 ] || fail "U13: the row ser 0 run exit $RC: $OUT $ERR"
[ -z "$(binds)" ] || fail "U13: the row ser 0 must call no bind: $(binds)"
[ "$(slot_lines 0)" = "$REF0" ] && [ "$(slot_lines 1)" = "$REF1" ] || fail "U13: the row ser 0 tokens differ from the reference: $OUT"
[ "$(sched_state)" = '"sched":{"via":"one","ser":"0","steps":"0","slices":"0","parked":"0"}' ] || fail "U13: the row ser 0 group sched: $(sched_state)"
# (g) the order of the plan hook: the slice first, then keep.first_step. A read from position 0 takes the shared start (the toy adopt call prints TOYADOPT <slot>) only when ONE slot runs.
printf 'BGEN 0 3 3,4,5,6,7\nBGEN 1 3 4,5,6,7,8\nQUIT\n' > "$O/sr/in_read.txt"
mk "$O/sra" "" ""; printf 'pair.sched.ser 1\npair.keep.pfx_step 4\n' >> "$O/sra/pair.txt"
TOY_SER=1 TOY_ADOPT=1 run "$O/sra" < "$O/sr/in_read.txt"
[ "$RC" = 0 ] || fail "U13: the first step run exit $RC: $OUT $ERR"
[ "$(printf '%s\n' "$OUT" | grep '^TOYADOPT' | tr '\n' ' ')" = "TOYADOPT 0 TOYADOPT 1 " ] || fail "U13: keep.first_step must run AFTER the slice (one slot, n_active 1): each slot takes the shared start one time: $OUT"
[ "$(binds)" = "0 0 1 " ] || fail "U13: the first step run bind order '0 0 1', got '$(binds)'"
mk "$O/sra0" "" ""; printf 'pair.sched.ser 0\npair.keep.pfx_step 4\n' >> "$O/sra0/pair.txt"
TOY_SER=3 TOY_ADOPT=1 run "$O/sra0" < "$O/sr/in_read.txt"
[ "$RC" = 0 ] || fail "U13: the control run (ser 0) exit $RC: $OUT $ERR"
if has "$OUT" "TOYADOPT"; then fail "U13: the control with 2 slots in one step must take no shared start (n_active 2): $OUT"; fi
# (h) a bind that the family does not give: ser 1 is one [one-fault] line, exit 2, no READY (TOY_SER unset: no serve_bind; 2: serve_bind sets no bind hook)
for ts in "" 2; do
    TOY_SER=$ts run "$O/sr" < "$O/sr/in.txt"
    if [ "$RC" != 2 ] || ! has "$ERR" "[one-fault]" || ! has "$ERR" "pair.sched.ser" || has "$OUT" "READY"; then fail "U13: ser 1 with no bind call (TOY_SER='$ts') must exit 2 with [one-fault] and the row name, no READY: rc $RC $ERR $OUT"; fi
done
# (i) bad row values: a fault with the name of the row, exit 2, no STATE line (--check)
for bad in "pair.sched.ser 2" "pair.sched.ser -1" "pair.sched.ser abc" "pair.sched.ser 0.5" "pair.sched.ser_slice -1" "pair.sched.ser_slice 1.5" "pair.sched.ser_slice x"; do
    mk "$O/srb" "" ""; printf '%s\n' "$bad" >> "$O/srb/pair.txt"
    run "$O/srb" --check < /dev/null
    if [ "$RC" != 2 ] || ! has "$ERR" "[one-fault]" || ! has "$ERR" "${bad% *}" || has "$OUT" "STATE"; then fail "U13: the row '$bad' must exit 2 and name the row, no STATE line: rc $RC $ERR $OUT"; fi
done
# 7b U2b PORT-BIND (RULING-ISEAM-HOLES 1.2 and 1.3): the optional port call serve_bind. The member NULL = the run of the parent; a toy with TOY_BIND=1 sets it.
# Check 1: the call count is 1, the call comes before the READY line, and Keep::cfg is set (the call is after keep.init). Check 2: a return of -1 = exit 2 and the text family.serve_bind with the why text,
# or the word refused when the family gives no text. Check 3: the member NULL and the member set (a bind that changes nothing) give the same tokens and the same STATE line.
mk "$O/pb" "" ""; printf 'pair.keep.pfx_step 7\n' >> "$O/pb/pair.txt"
printf 'GEN 6 5,6\nQUIT\n' > "$O/pb/in.txt"
run "$O/pb" < "$O/pb/in.txt"
[ "$RC" = 0 ] || fail "U2b: the run with the member serve_bind NULL: exit $RC: $OUT $ERR"
if has "$OUT" "TOYBIND"; then fail "U2b: the member is NULL, but the toy bind ran: $OUT"; fi
OUT_NULL=$OUT; STATE_NULL=$(printf '%s\n' "$ERR" | grep '^\[one-core\] STATE' | tail -1)
[ -n "$STATE_NULL" ] || fail "U2b: the run with the member NULL gave no STATE line: $ERR"
TOY_BIND=1 run "$O/pb" < "$O/pb/in.txt"
[ "$RC" = 0 ] || fail "U2b: the run with serve_bind set: exit $RC: $OUT $ERR"
[ "$(printf '%s\n' "$OUT" | grep -c '^TOYBIND')" = 1 ] || fail "U2b: serve_bind must be called ONE time: $OUT"
has "$OUT" "TOYBIND 1 pfx_step=7 drafters=0" || fail "U2b: the toy line is wrong (Keep::cfg.pfx_step must be 7: the call is after keep.init): $OUT"
lb=$(printf '%s\n' "$OUT" | grep -n '^TOYBIND' | head -1 | cut -d: -f1); lr=$(printf '%s\n' "$OUT" | grep -n 'READY' | head -1 | cut -d: -f1)
if [ -z "$lb" ] || [ -z "$lr" ] || [ "$lb" -ge "$lr" ]; then fail "U2b: serve_bind must be called before the READY line (lines '$lb', '$lr'): $OUT"; fi
DONE_MASK='s/^\(DONE [0-9]* [0-9]*\) [0-9.]* [0-9.]* /\1 T T /'   # the prompt_ms and decode_ms of the DONE line move with the load (one_proto.hpp:195): they must not decide the case
[ "$(printf '%s\n' "$OUT" | grep '^T \|^DONE\|^READY' | sed "$DONE_MASK")" = "$(printf '%s\n' "$OUT_NULL" | grep '^T \|^DONE\|^READY' | sed "$DONE_MASK")" ] || fail "U2b: a bind that changes nothing must not change the tokens of the run: [$OUT] against [$OUT_NULL]"
STATE_BIND=$(printf '%s\n' "$ERR" | grep '^\[one-core\] STATE' | tail -1)
[ "$STATE_BIND" = "$STATE_NULL" ] || fail "U2b: the STATE line differs with a bind that changes nothing: [$STATE_BIND] against [$STATE_NULL]"
TOY_BIND=2 run "$O/pb" < "$O/pb/in.txt"
if [ "$RC" != 2 ] || ! has "$ERR" "[one-fault]" || ! has "$ERR" "family.serve_bind" || ! has "$ERR" "toy refuses the bind"; then fail "U2b: a failing bind must exit 2 with family.serve_bind and the why text: rc $RC $ERR"; fi
if has "$OUT" "READY" || has "$OUT" "T 7"; then fail "U2b: a failing bind must stop the start before READY: $OUT"; fi
TOY_BIND=3 run "$O/pb" < "$O/pb/in.txt"
if [ "$RC" != 2 ] || ! has "$ERR" "family.serve_bind: refused"; then fail "U2b: a bind that gives no text must exit 2 with 'family.serve_bind: refused': rc $RC $ERR"; fi
# 7c ID3 U-MAIN (RULING-ID3-UNITS.md section 3, unit U-MAIN): the optional row pair.sched.keep, the drafter block for a family with fused calls and no chain calls, the plan hook order,
# the hook read_queued (to read_end), the hook resident, and the STATE numbers. Test family: TOY_NOPAGE=1 = the form of Inkling2 (no paged KV: one_main.cpp refuses a fused_step with a paged KV, see 9b);
# TOY_FUSED=2 = a working fused_step; TOY_FUSED_FOREST=1 = fused_forest. The toy has NO chain calls (toy_family.hpp:140-142 of the unit U-FUSED). All lines of the toy: the next token is token + 1.
dstate() { printf '%s\n' "$ERR" | grep '^\[one-core\] STATE' | tail -1 | grep -o '"draft":{[^}]*}'; }
dmk() {   # $1 = folder; the 4 rows pair.draft.* of a drafter that has no chain object (the chain rows win_cap, verify_tok_b and m.drafter.* are NOT given)
    mk "$1" "" ""; printf 'pair.draft.max_draft 3\npair.draft.head_tree 8\npair.draft.head_fused 8\npair.draft.forest 2\n' >> "$1/pair.txt"
}
# M1 a drafter kind and a family with fused_step and no chain calls: the start passes; INFO says drafting=<kind>; each of the 4 rows pair.draft.* removed = exit 2 and its name
dmk "$O/d1"
printf 'GEN 12 3\nQUIT\n' > "$O/d1/in.txt"
STRATA_ONE_DRAFTER=toyd TOY_NOPAGE=1 TOY_FUSED=2 run "$O/d1" < "$O/d1/in.txt"
[ "$RC" = 0 ] || fail "M1: a drafter kind + a family with fused_step and no chain calls must start: exit $RC: $OUT $ERR"
[ "$(printf '%s\n' "$OUT" | grep '^INFO ')" = "INFO engine=one family=toy slots=2 chunk=8 drafting=toyd batch_slots=2 slot_read=1 stop_ids=9" ] || fail "M1: the INFO line must say drafting=toyd: $OUT"
for row in max_draft head_tree head_fused forest; do
    dmk "$O/d1r"; grep -v "^pair.draft.$row " "$O/d1r/pair.txt" > "$O/d1r/p.tmp"; mv "$O/d1r/p.tmp" "$O/d1r/pair.txt"
    STRATA_ONE_DRAFTER=toyd TOY_NOPAGE=1 TOY_FUSED=2 run "$O/d1r" < "$O/d1/in.txt"
    if [ "$RC" != 2 ] || ! has "$ERR" "[one-fault]" || ! has "$ERR" "pair.draft.$row"; then fail "M1: the row pair.draft.$row removed must exit 2 and name the row: rc $RC $ERR"; fi
done
# M1b the run: the same tokens as the run with the drafter off; the fused step ran (STATE draft.fused_rounds above 0); 1 slot = no forest round
printf 'GEN 12 3\nQUIT\n' > "$O/d1/in.txt"
run "$O/d1" < "$O/d1/in.txt"; REFD=$(printf '%s\n' "$OUT" | grep '^T \|^DONE' | sed 's/^DONE \([0-9]*\) \([0-9]*\) [0-9.]* [0-9.]* \([a-z]*\) .*$/DONE \1 \2 \3/' | tr '\n' ';')
[ "$RC" = 0 ] && [ -n "$REFD" ] || fail "M1b: the reference run (no drafter) gave no tokens: rc $RC $OUT $ERR"
if has "$ERR" '"draft"'; then fail "M6: the drafter is off (no switch): the STATE line must hold no group draft: $ERR"; fi
STRATA_ONE_DRAFTER=toyd TOY_NOPAGE=1 TOY_FUSED=2 run "$O/d1" < "$O/d1/in.txt"
[ "$(printf '%s\n' "$OUT" | grep '^T \|^DONE' | sed 's/^DONE \([0-9]*\) \([0-9]*\) [0-9.]* [0-9.]* \([a-z]*\) .*$/DONE \1 \2 \3/' | tr '\n' ';')" = "$REFD" ] || fail "M1b: the fused run must give the tokens of the run with no drafter: $OUT against [$REFD]"
[ "$(dstate)" = '"draft":{"via":"one","fused_rounds":"2","forest_rounds":"0","offered":"6","accepted":"4"}' ] || fail "M6: the STATE group draft of the 1 slot fused run: $(dstate)"
# M2 no chain calls and no fused_step: exit 2 with the text of the ruling (no READY)
STRATA_ONE_DRAFTER=toyd TOY_NOPAGE=1 run "$O/d1" < "$O/d1/in.txt"
if [ "$RC" != 2 ] || ! has "$ERR" "[one-fault]" || ! has "$ERR" "STRATA_ONE_DRAFTER=toyd: the family gives not all 3 chain calls and no fused_step" || has "$OUT" "READY"; then fail "M2: no chain calls and no fused_step must exit 2 with the ruling text: rc $RC $ERR $OUT"; fi
# M1c the forest: 2 slots, cfg.forest 2, a family with fused_forest: the forest rounds run (no family step with verify rows), the tokens are the tokens of the run with no drafter
printf 'BGEN 0 12 slot_read=1 3\nBGEN 1 12 slot_read=1 5\nQUIT\n' > "$O/d1/in2.txt"
TOY_SER=3 run "$O/d1" < "$O/d1/in2.txt"; REF2=$(slot_lines 0; slot_lines 1)
[ "$RC" = 0 ] && [ -n "$REF2" ] || fail "M1c: the 2 slot reference run (no drafter) gave no tokens: rc $RC $OUT $ERR"
dmk "$O/d1k"; printf 'pair.sched.keep 2\n' >> "$O/d1k/pair.txt"   # the read-first pick (keep 2) runs the 2 reading slots one after the other; then both slots write and the forest forms
TOY_SER=3 STRATA_ONE_DRAFTER=toyd TOY_NOPAGE=1 TOY_FUSED=2 TOY_FUSED_FOREST=1 run "$O/d1k" < "$O/d1/in2.txt"
[ "$RC" = 0 ] || fail "M1c: the forest run exit $RC: $OUT $ERR"
[ "$(slot_lines 0; slot_lines 1)" = "$REF2" ] || fail "M1c: the forest run must give the tokens of the run with no drafter: $OUT against [$REF2]"
[ "$(dstate)" = '"draft":{"via":"one","fused_rounds":"1","forest_rounds":"1","offered":"9","accepted":"7"}' ] || fail "M6: the STATE group draft of the 2 slot forest run: $(dstate)"
# M3 pair.sched.keep: no bind call = exit 2 with the row name; the text of the plan hook (the old text stays its prefix, the form of the U13 check above)
mk "$O/k1" "" ""; printf 'pair.sched.keep 2\n' >> "$O/k1/pair.txt"
printf 'QUIT\n' > "$O/k1/in.txt"
for ts in "" 2; do
    TOY_SER=$ts run "$O/k1" < "$O/k1/in.txt"
    if [ "$RC" != 2 ] || ! has "$ERR" "[one-fault]" || ! has "$ERR" "the row pair.sched.keep is above 0, but the family gave no bind call" || has "$OUT" "READY"; then fail "M3: keep 2 with no bind call (TOY_SER='$ts') must exit 2 with the row name, no READY: rc $RC $ERR $OUT"; fi
done
for bad in "pair.sched.keep -1" "pair.sched.keep 65" "pair.sched.keep abc" "pair.sched.keep 1.5"; do
    mk "$O/kb" "" ""; printf '%s\n' "$bad" >> "$O/kb/pair.txt"
    run "$O/kb" --check < /dev/null
    if [ "$RC" != 2 ] || ! has "$ERR" "[one-fault]" || ! has "$ERR" "pair.sched.keep" || has "$OUT" "STATE"; then fail "M3: the row '$bad' must exit 2 and name the row, no STATE line: rc $RC $ERR $OUT"; fi
done
TOY_SER=3 run "$O/k1" < "$O/k1/in.txt"
[ "$RC" = 0 ] || fail "M3: keep 2 with a bind call must start: exit $RC: $OUT $ERR"
PL=$(grep -n 'serve.hooks.plan = ' "$SRC" | head -1 | cut -d: -f1)
sed -n "${PL}p" "$SRC" | grep -qF 'sched.plan(s, n, sole); keep.first_step(s, n, sole); sched.keep_k(s, n, sole); keep.first_step(s, n, sole);' || fail "M3: the plan hook must read: sched.plan; keep.first_step; sched.keep_k; keep.first_step (line '$PL')"
# M4 the call order. ONE slot from position 0: the shared start (adopt) first, then the bind. A read-first park (2 slots read, the older one runs alone): the bind first, then the adopt.
mk "$O/k2" "" ""; printf 'pair.sched.keep 2\npair.keep.pfx_step 4\n' >> "$O/k2/pair.txt"
printf 'BGEN 0 3 3,4,5,6,7\nQUIT\n' > "$O/k2/in1.txt"
printf 'BGEN 0 3 3,4,5,6,7\nBGEN 1 3 4,5,6,7,8\nQUIT\n' > "$O/k2/in2.txt"
order() { printf '%s\n' "$OUT" | grep '^TOYSER\|^TOYADOPT' | sed 's/^TOYSER bind /B/;s/^TOYADOPT /A/' | tr '\n' ' '; }
TOY_SER=3 TOY_ADOPT=1 run "$O/k2" < "$O/k2/in1.txt"
[ "$RC" = 0 ] || fail "M4: the 1 slot run exit $RC: $OUT $ERR"
case "$(order)" in "A0 B0 "*) ;; *) fail "M4: 1 slot from position 0: the adopt (A0) must come before the bind (B0), got '$(order)'";; esac
TOY_SER=3 TOY_ADOPT=1 run "$O/k2" < "$O/k2/in2.txt"
[ "$RC" = 0 ] || fail "M4: the 2 slot run exit $RC: $OUT $ERR"
case "$(order)" in "B0 A0 "*) ;; *) fail "M4: a read-first park: the bind (B0) must come before the adopt (A0), got '$(order)'";; esac
[ "$(printf '%s\n' "$OUT" | grep -c '^DONE')" = 2 ] || fail "M4: the 2 slot run must end 2 requests with DONE: $OUT"
# M4b the hook resident reaches SchedPlan: 2 writing slots, keep 1, only slot 1 on the card: the slot that stays is slot 1 (the first bind of the cut)
mk "$O/k3" "" ""; printf 'pair.sched.keep 1\n' >> "$O/k3/pair.txt"
printf 'BGEN 0 4 slot_read=1 3\nBGEN 1 4 slot_read=1 4\nQUIT\n' > "$O/k3/in.txt"
TOY_SER=3 run "$O/k3" < "$O/k3/in.txt"
[ "$RC" = 0 ] || fail "M4b: the keep 1 run (no resident hook) exit $RC: $OUT $ERR"
REFK=$(slot_lines 0; slot_lines 1); R0=$(binds)
TOY_SER=3 TOY_RESIDENT=1 run "$O/k3" < "$O/k3/in.txt"
[ "$RC" = 0 ] || fail "M4b: the keep 1 run (resident = 1) exit $RC: $OUT $ERR"
[ "$(slot_lines 0; slot_lines 1)" = "$REFK" ] || fail "M4b: the tokens of the keep 1 run must not change with the resident hook: $OUT"
[ "$(binds)" != "$R0" ] || fail "M4b: the hook resident (only slot 1 on the card) must change the choice of the cut: the bind list is the same '$R0': $OUT"
case "$(binds)" in "1 "*) ;; *) fail "M4b: the resident slot 1 must be the first slot that stays (bind list starts with 1), got '$(binds)'";; esac
# M5 one read_end(slot, prompt_len) for each read chunk (the chunk is 8, the prompt 20 tokens: 3 chunks)
printf 'GEN 3 3,4,5,6,7,3,4,5,6,7,3,4,5,6,7,3,4,5,6,7\nQUIT\n' > "$O/s/in20.txt"
TOY_READEND=1 run "$O/s" < "$O/s/in20.txt"
[ "$RC" = 0 ] || fail "M5: the 20 token run exit $RC: $OUT $ERR"
[ "$(printf '%s\n' "$OUT" | grep '^TOYREADEND' | tr '\n' ';')" = "TOYREADEND 0 20;TOYREADEND 0 20;TOYREADEND 0 20;" ] || fail "M5: one read_end(slot 0, 20) for each of the 3 read chunks: $OUT"
# M6 the STATE numbers. keep row only: the group sched holds via, keep, keep_cuts, read_first (the group of the serial slice is not there). Both rows: the numbers of ser first, then the 3 numbers of keep.
sched_full() { printf '%s\n' "$ERR" | grep '^\[one-core\] STATE' | tail -1 | grep -o '"sched":{[^}]*}'; }
TOY_SER=3 run "$O/k3" < "$O/k3/in.txt"
[ "$(sched_full)" = '"sched":{"via":"one","keep":"1","keep_cuts":"4","read_first":"0"}' ] || fail "M6: the STATE group sched of the keep 1 run: $(sched_full)"
TOY_SER=3 TOY_ADOPT=1 run "$O/k2" < "$O/k2/in2.txt"
[ "$(sched_full)" = '"sched":{"via":"one","keep":"2","keep_cuts":"0","read_first":"2"}' ] || fail "M6: the STATE group sched of the read-first run: $(sched_full)"
mk "$O/k4" "" ""; printf 'pair.sched.ser 1\npair.sched.keep 2\n' >> "$O/k4/pair.txt"
TOY_SER=1 run "$O/k4" < "$O/sr/in.txt"
[ "$RC" = 0 ] || fail "M6: the ser 1 + keep 2 run exit $RC: $OUT $ERR"
has "$(sched_full)" '"sched":{"via":"one","ser":"1","steps":"6","slices":"2","parked":"3","keep":"2","keep_cuts":"0","read_first":"0"}' || fail "M6: the STATE group sched of the ser + keep run: $(sched_full)"
# 8 the room: a request that the pool cannot hold is ONE ERR line (capacity_refused); a small request after it runs (the room is 12 blocks of 16 positions)
mk "$O/q" "" ""
printf 'GEN 250 5\nGEN 2 5\nQUIT\n' > "$O/q/in.txt"
TOY_ROOM_B=196608 run "$O/q" < "$O/q/in.txt"
[ "$RC" = 0 ] || fail "the room run exit $RC: $OUT $ERR"
if [ "$(printf '%s\n' "$OUT" | grep -c '^ERR')" != 1 ] || ! has "$OUT" "capacity_refused"; then fail "the big request must give ONE ERR line capacity_refused: $OUT"; fi
if ! has "$OUT" "T 6" || ! has "$OUT" "T 7"; then fail "the small request after the refusal did not run: $OUT"; fi
# 9 a bad request line is an ERR line, not an exit
printf 'NOPE\nQUIT\n' > "$O/s/in3.txt"
run "$O/s" < "$O/s/in3.txt"
if [ "$RC" != 0 ] || ! has "$OUT" "ERR"; then fail "an unknown command must give an ERR line and exit 0: rc $RC $OUT"; fi

# 9b N3: a family with a fused_step and a paged KV is refused at the start: exit 2 and a named message
mk "$O/fu" "" ""
TOY_FUSED=1 run "$O/fu" --check < /dev/null
if [ "$RC" != 2 ] || ! has "$ERR" "fused_step with a paged KV"; then fail "fused_step with a paged KV must exit 2 and name fused_step: rc $RC $ERR"; fi
# 9c B1 (E2-WAVE234-r1-opus): a family with a paged KV gets NO park store, also when a data row asks for it. The toy saves a prompt-end checkpoint (TOY_SAVE=1).
# 3 requests on the one slot: A, B (an other prompt: the whole-image port of the old code parks A), then A again (the old code puts it back by unpark, with no reset of the block table).
mk "$O/pk" "" ""
sed -i '/^max_slots 2$/d' "$O/pk/pair.txt"
printf 'max_slots 1\nkeep.ckpt_min_prompt 2\npark.ram_mib 64\npark.min_tokens 1\n' >> "$O/pk/pair.txt"
TOY_SAVE=1 run "$O/pk" < <(printf 'GEN 2 3,4,5\n'; sleep 0.4; printf 'GEN 2 6,7,8\n'; sleep 0.4; printf 'GEN 2 3,4,5,6\n'; sleep 0.4; printf 'QUIT\n')   # one line at a time: the one slot is free for each
[ "$RC" = 0 ] || fail "the park run exit $RC: $OUT $ERR"
has "$ERR" "conversation cache: the family pages its KV" || fail "a paged family with the row pair.park.ram_mib must log that the park store is not used: $ERR"
if has "$ERR" "parked in host RAM" || has "$ERR" "put back"; then fail "a paged family must not park a conversation: $ERR"; fi
if [ "$(printf '%s\n' "$OUT" | grep -c '^DONE')" != 3 ]; then fail "the park run must end 3 requests with DONE: $OUT"; fi
tl=$(printf '%s\n' "$OUT" | grep '^T ' | tr '\n' ';')   # the tokens are the last prompt token + 1, then +1 again; B stops at 9
[ "$tl" = "T 6;T 7;T 9;T 7;T 8;" ] || fail "the park run gave the tokens '$tl', not 'T 6;T 7;T 9;T 7;T 8;': $OUT"
if has "$OUT" "RESUME"; then fail "a paged family must read the whole prompt again: no RESUME line: $OUT"; fi
# 9c2 Q4HOT round 2 (B1, M2, M3): the row pair.park.ram_mib -1 sizes the park list from the LIVE MemAvailable after the load (core/one_store.hpp mem_available_bytes), never from the
# static row pc.mem.avail_gb (a sample from before the load), and the floor is the owner row owner.min_avail_ram_gb (no second floor row). The static row is set to 4000 GB here: a core that reads it
# logs "MemAvailable 4096000 MiB". The live reading must be near /proc/meminfo.
mk "$O/pa" "" ""
printf 'pc.mem.avail_gb 4000\nowner.min_avail_ram_gb 1\n' >> "$O/pa/pc.txt"
printf 'park.ram_mib -1\npark.min_tokens 1\npark.auto_pct 40\npark.auto_cap_mib 8192\npark.auto_min_mib 1024\npark.auto_step_mib 256\n' >> "$O/pa/pair.txt"
printf 'QUIT\n' > "$O/pa/in.txt"
run "$O/pa" < "$O/pa/in.txt"
[ "$RC" = 0 ] || fail "Q4HOT B1: the auto park run exit $RC: $OUT $ERR"
has "$ERR" "conversation cache sized from the live free RAM" || fail "Q4HOT B1: the row pair.park.ram_mib -1 must log the live sizing: $ERR"
live_mib=$(printf '%s\n' "$ERR" | sed -n 's/.*MemAvailable \([0-9][0-9]*\) MiB.*/\1/p' | head -1)
real_mib=$(awk '/^MemAvailable:/ {print int($2/1024)}' /proc/meminfo)
[ -n "$live_mib" ] || fail "Q4HOT B1: the log line gives no MemAvailable number: $ERR"
[ "$live_mib" -lt 4096000 ] || fail "Q4HOT B1: the sizing used the static row pc.mem.avail_gb (4096000 MiB), not the live RAM: $ERR"
if [ "$live_mib" -gt $((real_mib * 2 + 1024)) ] || [ "$((live_mib * 2 + 1024))" -lt "$real_mib" ]; then fail "Q4HOT B1: the logged MemAvailable $live_mib MiB is far from /proc/meminfo $real_mib MiB: $ERR"; fi
has "$ERR" "floor owner.min_avail_ram_gb 1024 MiB" || fail "Q4HOT M3: the floor must be the owner row owner.min_avail_ram_gb (1024 MiB here): $ERR"
if grep -q 'auto_min_free' "$SRC"; then fail "Q4HOT M3: a second RAM floor row (auto_min_free) is in one_main.cpp"; fi
# 9d ID3 U-WORK (ESC-ID3-HOLES section 2, change 2): the optional port call work(slot, on, queue_depth). The toy family has a recorder (TOY_WORK=1; =2 also waits for the input lines, so that the depth is not a race).
# The recorder prints TOYWORK <slot> <on> <depth>; slot_reset prints TOYRESET <slot>. The lines of one run are in the order of the calls (one stream: stdout).
wk_seq() { printf '%s\n' "$OUT" | grep -E '^(TOYWORK|TOYRESET|BDONE)' | sed '/^TOYWORK/,$!d' | awk '{ if ($1 == "BDONE") print $1 " " $2; else print $0 }' | tr '\n' ';'; }
wk_on() { printf '%s\n' "$OUT" | grep -c '^TOYWORK [0-9]* 1 '; }
wk_off() { printf '%s\n' "$OUT" | grep -c '^TOYWORK [0-9]* 0 '; }
mk "$O/wk" "" ""
# WK1: one BGEN. work(s,1,d) after the room check and BEFORE the slot reset (the toy slot_reset runs in the reuse hook of the keeper), then work(s,0,d) BEFORE the BDONE line (the protocol line is last)
printf 'BGEN 0 3 slot_read=1 3\n' > "$O/wk/in1.txt"
TOY_WORK=2 run "$O/wk" < "$O/wk/in1.txt"
[ "$RC" = 0 ] || fail "WK1: the run exit $RC: $OUT $ERR"
[ "$(wk_seq)" = "TOYWORK 0 1 0;TOYRESET 0;TOYWORK 0 0 0;BDONE 0;" ] || fail "WK1: the order of the calls must be work(0,1,0), slot_reset, work(0,0,0), the BDONE line; got '$(wk_seq)'"
# WK2: a BGEN with max_new 1 and no slot_read: the first token ends the request at its admit (one_serve_step.hpp, the branch !rq.admitted with cont false: StepHooks::admit_end, no finish call): work(s,1), then work(s,0)
printf 'BGEN 0 1 3\n' > "$O/wk/in2.txt"
TOY_WORK=2 run "$O/wk" < "$O/wk/in2.txt"
[ "$RC" = 0 ] || fail "WK2: the run exit $RC: $OUT $ERR"
has "$OUT" "BADM 0 0" || fail "WK2: the request did not end at its admit (no BADM 0 0 line, cont 0): $OUT"
[ "$(printf '%s\n' "$OUT" | grep '^TOYWORK' | tr '\n' ';')" = "TOYWORK 0 1 0;TOYWORK 0 0 0;" ] || fail "WK2: a request that ends at its admit must give work(0,1,0) then work(0,0,0) (admit_end); got '$(printf '%s\n' "$OUT" | grep '^TOYWORK' | tr '\n' ';')'"
# WK3: a refused request gives NO call: (a) a prompt that is out of range (300 tokens, the context is 256), (b) the room refusal (the room of the pool is 12 blocks, test 8). A small request after the refusals gives the pair on and off.
ids=$(printf '3,%.0s' $(seq 1 300)); ids=${ids%,}
printf 'BGEN 0 3 %s\n' "$ids" > "$O/wk/in3a.txt"
TOY_WORK=2 run "$O/wk" < "$O/wk/in3a.txt"
[ "$RC" = 0 ] || fail "WK3a: the run exit $RC: $OUT $ERR"
has "$OUT" "prompt length out of range" || fail "WK3a: no refusal of the long prompt: $OUT"
[ "$(wk_on)$(wk_off)" = "00" ] || fail "WK3a: a refused request (prompt length out of range) must give no work call: $OUT"
TOY_WORK=1 TOY_ROOM_B=196608 run "$O/wk" < <(printf 'GEN 250 5\n'; sleep 0.4; printf 'GEN 2 5\nQUIT\n')
[ "$RC" = 0 ] || fail "WK3b: the run exit $RC: $OUT $ERR"
if [ "$(printf '%s\n' "$OUT" | grep -c '^ERR')" != 1 ] || ! has "$OUT" "capacity_refused"; then fail "WK3b: the big request must give ONE ERR line capacity_refused: $OUT"; fi
[ "$(wk_on)$(wk_off)" = "11" ] || fail "WK3b: the room refusal must give no work call; only the small request gives the pair (on 1, off 1); got on $(wk_on) off $(wk_off): $OUT"
# WK4: the cancel of an active request (BSTOP) ends through Step::finish with the reason cancel: work(s,0). The BSTOP line waits in the queue when the BGEN line is accepted: the depth of the admit is 1, the depth of the end is 0.
printf 'BGEN 0 50 3,4\nBSTOP 0\n' > "$O/wk/in4.txt"
TOY_WORK=2 run "$O/wk" < "$O/wk/in4.txt"
[ "$RC" = 0 ] || fail "WK4: the run exit $RC: $OUT $ERR"
has "$OUT" "cancel" || fail "WK4: the request did not end with the reason cancel: $OUT"
[ "$(printf '%s\n' "$OUT" | grep '^TOYWORK' | tr '\n' ';')" = "TOYWORK 0 1 1;TOYWORK 0 0 0;" ] || fail "WK4: a cancel must give work(0,1,1) then work(0,0,0); got '$(printf '%s\n' "$OUT" | grep '^TOYWORK' | tr '\n' ';')'"
# WK5: 3 BGEN lines are in the queue before the first read (the toy waits in serve_bind: tests/one/stub/hold_input.hpp). The 3 admits give the depth 2, 1, 0 (the lines that still wait).
printf 'BGEN 0 3 slot_read=1 3\nBGEN 1 3 slot_read=1 4\nBGEN 2 3 slot_read=1 5\n' > "$O/wk/in5.txt"
TOY_WORK=2 run "$O/wk" --max-slots 3 < "$O/wk/in5.txt"
[ "$RC" = 0 ] || fail "WK5: the run exit $RC: $OUT $ERR"
[ "$(printf '%s\n' "$OUT" | grep '^TOYWORK [0-9]* 1 ' | tr '\n' ';')" = "TOYWORK 0 1 2;TOYWORK 1 1 1;TOYWORK 2 1 0;" ] || fail "WK5: the 3 admit calls must be work(0,1,2) work(1,1,1) work(2,1,0); got '$(printf '%s\n' "$OUT" | grep '^TOYWORK [0-9]* 1 ' | tr '\n' ';')'"
[ "$(wk_off)" = 3 ] || fail "WK5: each of the 3 requests must give one work(s,0): $OUT"
# WK6: a family with work NULL (TOY_WORK unset): no call and no toy line, the same protocol lines and the same STATE line as a family with the recorder (the hooks change no byte of the protocol, the state or the tokens)
state_line() { printf '%s\n' "$ERR" | grep '^\[one-core\] STATE' | tail -1 | sed 's/"[a-z_]*_ms":"[0-9.]*"/"_ms":"x"/g'; }
proto_lines() { printf '%s\n' "$OUT" | grep -v '^TOY' | sed 's/^\(BDONE [0-9]* [0-9]* [a-z]*\) .*/\1/; s/^\(DONE\) .*/\1/'; }
TOY_WORK=2 run "$O/wk" --max-slots 3 < "$O/wk/in5.txt"; P_ON=$(proto_lines); S_ON=$(state_line)
run "$O/wk" --max-slots 3 < "$O/wk/in5.txt"
[ "$RC" = 0 ] || fail "WK6: the run with work NULL exit $RC: $OUT $ERR"
[ "$(printf '%s\n' "$OUT" | grep -c '^TOY')" = 0 ] || fail "WK6: a family with work NULL gave a TOY line (a call of work or of the recorder): $OUT"
[ -n "$(state_line)" ] || fail "WK6: no STATE line in the run with work NULL: $ERR"
[ "$(state_line)" = "$S_ON" ] || fail "WK6: the STATE line with work NULL differs from the STATE line with the recorder: [$(state_line)] against [$S_ON]"
[ "$(proto_lines)" = "$P_ON" ] || fail "WK6: the protocol lines with work NULL differ from the lines with the recorder"
# the form of the 3 hook binds in the one main: only when the family has the call (a family with work NULL gets no hook)
grep -q 'if (fam->work != nullptr) {' "$SRC" || fail "WK6: the hooks of work must be set only inside: if (fam->work != nullptr) {"
# 10 the source rules of the unit (what the design and the page require)
M=$SRC
[ "$(grep -c 'getenv' "$M")" = 0 ] || fail "one_main.cpp reads the environment with getenv (use strata_one_env)"
l1=$(grep -n 'serve.hooks.draft = draft.hook();' "$M" | head -1 | cut -d: -f1); l2=$(grep -n 'serve.hooks.after_pass = draft.after_hook();' "$M" | head -1 | cut -d: -f1)
if [ -z "$l1" ] || [ -z "$l2" ] || [ $((l2 - l1)) != 1 ]; then fail "serve.hooks.draft and serve.hooks.after_pass must be set together, on 2 following lines (lines '$l1' and '$l2')"; fi
n=$(grep -c '^strata_family\* strata_one_family(void);\|^int strata_one_open_reader(\|^bool strata_one_dev_read(' "$M"); [ "$n" = 3 ] || fail "the build symbols must be exactly 3, found $n"
for w in 'class [A-Za-z0-9_]*Sched' 'class [A-Za-z0-9_]*KvPool' 'class [A-Za-z0-9_]*Loader' 'std::map<std::string, *strata_family'; do
    if grep -q -- "$w" "$M"; then fail "one_main.cpp holds the form '$w' (a second scheduler, pool, loader or a registry)"; fi
done
for r in m.vocab m.hidden_size m.eos_token_id m.reserve.m_forest_cap pair.serve.seed pair.serve.read_chunk; do grep -q "\"$r\"" "$M" || fail "the row $r is not in the table of rows of one_main.cpp"; done
# every hook and call that the reports name for MAIN is in the file
for w in 'cmds.hidden =' 'sc.hidden' 'sc.stop_ids' 'sc.card_tok' 'step.mem =' 'fam->kv_table = &e.mem' 'kv_pos_bytes' 'mem_state_from_spec' 'state_slot_b' 'pair.pool.slots_max' \
         'keep.bind_mem' 'keep.family_park_port' 'keep.first_step' 'keep.idle' 'keep.at_end' 'keep.pre' 'keep.reuse' 'keep.started' 'keep.ckpt_save' 'keep.read_fed' 'give_to_kv' 'take_from_kv' \
         'admit_request' 'draft.cfg.max_draft' 'draft.cfg.head_tree' 'draft.cfg.head_fused' 'draft.cfg.forest' 'draft.cfg.tap_elem_bytes' 'mem_commit' 'prepare_write'; do
    grep -q -- "$w" "$M" || fail "one_main.cpp does not hold '$w'"
done
# U13 CORE-SER (RULING-L-DPSSER.md 3): the 2 rows are in the table; the plan hook calls the slice FIRST and keep.first_step SECOND (the order of ink_serve.h:1090-1121); the bind is the hook that the family gave to the drafter;
# the object is the one of the core (no copy of a rule here: the main holds no slice code)
for r in pair.sched.ser pair.sched.ser_slice; do grep -q "\"$r\"" "$M" || fail "U13: the row $r is not in the table of rows of one_main.cpp"; done
pl=$(grep -n 'serve.hooks.plan = ' "$M" | head -1 | cut -d: -f1)
[ -n "$pl" ] && sed -n "${pl}p" "$M" | grep -q 'sched\.plan(s, n, sole); keep\.first_step(s, n, sole);' || fail "U13: the plan hook must call sched.plan(s, n, sole) FIRST and keep.first_step(s, n, sole) second (line '$pl')"
grep -q 'sched\.bind = draft\.hooks\.bind;' "$M" || fail "U13: sched.bind must be draft.hooks.bind (the call that serve_bind gave)"
b1=$(grep -n 'fam->serve_bind(' "$M" | head -1 | cut -d: -f1); b2=$(grep -n 'sched\.bind = draft\.hooks\.bind;' "$M" | head -1 | cut -d: -f1)
if [ -z "$b1" ] || [ -z "$b2" ] || [ "$b2" -le "$b1" ]; then fail "U13: sched.bind must be set AFTER the serve_bind call (lines '$b1', '$b2')"; fi
for w in 'one_sched_slice_ends\|one_sched_next_lead\|\.park(\|lead_id'; do
    if grep -q -- "$w" "$M"; then fail "U13: one_main.cpp holds a slice rule ('$w'): the rules are in SchedPlan and one_sched.hpp"; fi
done
# the order of the setup: kv_table is set before the slots are opened (E2-PORT-FIX2 open item 2)
a1=$(grep -n 'fam->kv_table = &e.mem' "$M" | head -1 | cut -d: -f1); a2=$(grep -n 'slots.open(fam' "$M" | head -1 | cut -d: -f1)
if [ -z "$a1" ] || [ -z "$a2" ] || [ "$a1" -ge "$a2" ]; then fail "kv_table must be set before Slots::open (lines '$a1', '$a2')"; fi
# U2b (RULING-ISEAM-HOLES 1.3): the call line of serve_bind is after draft.add( and before sv::Serve serve(; it stands one time; the guard is "!= nullptr"; the build symbols stay 3 (checked above).
c1=$(grep -n 'fam->serve_bind(' "$M" | head -1 | cut -d: -f1); c2=$(grep -n 'draft\.add(' "$M" | tail -1 | cut -d: -f1); c3=$(grep -n 'sv::Serve serve(' "$M" | head -1 | cut -d: -f1)
if [ -z "$c1" ] || [ -z "$c2" ] || [ -z "$c3" ] || [ "$c1" -le "$c2" ] || [ "$c1" -ge "$c3" ]; then fail "U2b: the line fam->serve_bind( must be after draft.add( and before sv::Serve serve( (lines '$c1', '$c2', '$c3')"; fi
[ "$(grep -c 'fam->serve_bind(' "$M")" = 1 ] || fail "U2b: one_main.cpp must call fam->serve_bind( ONE time"
grep -q 'fam->serve_bind != nullptr' "$M" || fail "U2b: the call of serve_bind must be guarded by fam->serve_bind != nullptr (a NULL member is the family of the parent)"
grep -q '"family.serve_bind: "' "$M" || fail "U2b: a non-zero return must give the fault text family.serve_bind: "
# the member in the port: after kv_pos_bytes and before kv_table, the exact signature; Qwen4 and the toy-free families set no value (the struct is zero-filled: no member is named)
FH=$S/src/one/core/one_family.hpp
f1=$(grep -n '(\*kv_pos_bytes)' "$FH" | head -1 | cut -d: -f1); f2=$(grep -n 'int  *(\*serve_bind)(struct strata_family\*, void\* keep, void\* draft, char\* why, size_t nwhy);' "$FH" | head -1 | cut -d: -f1); f3=$(grep -n 'const void\* kv_table;' "$FH" | head -1 | cut -d: -f1)
if [ -z "$f1" ] || [ -z "$f2" ] || [ -z "$f3" ] || [ "$f2" -le "$f1" ] || [ "$f2" -ge "$f3" ]; then fail "U2b: the member serve_bind (exact signature) must stand after kv_pos_bytes and before kv_table in one_family.hpp (lines '$f1', '$f2', '$f3')"; fi
if grep -q 'serve_bind' "$S/src/qwen4/qwen4_family.hpp"; then fail "U2b: the Qwen4 family must not set serve_bind (the member stays zero: no change of behavior)"; fi
# ID3 U-MAIN source rules (RULING-ID3-UNITS section 3, U-MAIN items 1 to 6): the row, the chain object only with 3 chain calls, the fault only with no chain calls AND no fused_step, the 2 hook binds, the STATE numbers
grep -q '"pair.sched.keep", 0, 64, false' "$M" || fail "ID3: the row pair.sched.keep {0, 64, optional} is not in the table of rows of one_main.cpp"
grep -q 'R_SCHED_KEEP' "$M" || fail "ID3: one_main.cpp does not name R_SCHED_KEEP"
grep -q 'const bool has_chain = strata_fam_chain_valid(fam) != 0;' "$M" || fail "ID3: the drafter block must hold: const bool has_chain = strata_fam_chain_valid(fam) != 0;"
grep -q '!has_chain && fam->fused_step == nullptr' "$M" || fail "ID3: the fault of the drafter block must run only when !has_chain && fam->fused_step == nullptr"
grep -q 'sched.keep = (int) R.n(R_SCHED_KEEP); sched.resident = draft.hooks.resident;' "$M" || fail "ID3: sched.keep and sched.resident must be set from the row and the drafter hooks"
grep -q 'step.hooks.read_queued = \[&draft\](sv::Req& r) { if (draft.hooks.read_end) draft.hooks.read_end(r.slot, r.prompt_len); };' "$M" || fail "ID3: step.hooks.read_queued must call draft.hooks.read_end(r.slot, r.prompt_len)"
for w in 'keep_cuts' 'read_first' 'fused_rounds' 'forest_rounds'; do grep -q "\"$w\"" "$M" || fail "ID3: the STATE number $w is not written by one_main.cpp"; done
echo "PASS MAIN"
