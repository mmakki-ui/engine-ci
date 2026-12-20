#!/bin/bash
# CORE-HOOKS.sh - unit U-CORE-HOOKS (plan row 43, gates G4 and G5, target claim 1: each lever once in the core). Host test. ASD-STE100. Needs g++ and python3 only (no CUDA, no card, no box).
# Rule R2 of ONE.sh: each core file is in each of the 3 dependency lists. This unit closes the lines that an honest change can close, and it starts the VRAM guard in the one main.
# Cases (each failure text names its case):
#   S1  one_stream.hpp is a file of one/opt (plan order): not in one/core; the include of inkling2/ink_e2.h names one/opt (the only family with a call); the dead include of qwen4/qwen4_one_hub.hpp is gone; no file of engine/src names the old path.
#   S2  one_reader_none.hpp is a file of the DeepSeek folder (dsv41/ds4_reader_none.hpp), not of the core: only DeepSeek reads its model files before the core starts. Its one include is in ds4_one_seam.hpp.
#   S3  the VRAM guard starts in the one main, one time, at the end of open_card (the start and each swap), with the card read of the family. The families do not start it in the build of the one main:
#       ds4_main.cpp and ink_cuda_backend.cu keep their call for the old binary inside #ifndef DS4_ONE_LOOP and #ifndef INK_ONE_LOOP. Qwen4 has no call.
#   V1  STRATA_ONE_VRAM_GUARD unset: no group vram_guard in STATE (the parent: nothing read, nothing printed).
#   V2  =1 with LOW 256 and HIGH 1024: the group vram_guard holds via one, engine one, on 1, status driver, low_mib 256, high_mib 1024; the engine serves as before.
#   V3  =0: the group holds on 0 and no status.
#   V4  the card read of the family fails when the guard starts: status says why, the engine runs and ends with exit 0 (a guard that cannot start never stops the engine).
#   V5  OOM: the card has 100 MiB free (below LOW 256): the guard that the main started advises SHED of 540 MiB (to the middle of the band, 640 MiB); with 15000 MiB free it advises nothing.
#   V7  a full card (0 MiB free) and a PC with no row pc.gpu.vram_mib: the guard starts (the card total is never 0) and advises SHED; the card total is the row pc.gpu.vram_mib when it is there (V5).
#   V8  a family that answers true with a negative free value (-1 = not known): the guard has no source, never a huge free value.
#   V6  a bad switch (STRATA_ONE_VRAM_GUARD=2) is a fault with exit 2 that names the switch (the one rule of env::bad), also when no family code runs first.
# ONE_MAIN_SRC (default src/one/one_main.cpp): the file under test (the mutation runs and the base run use it). CH_ROOT (default: the engine folder of this script): the tree under test.
set -u
trap '' PIPE
D=$(cd "$(dirname "$0")" && pwd)
S=${CH_ROOT:-$(cd "$D/../../.." && pwd)}            # the engine folder
SRC=${ONE_MAIN_SRC:-$S/src/one/one_main.cpp}
O=${TMPDIR:-/tmp}/core_hooks_test.$$
mkdir -p "$O"; trap 'rm -rf "$O"' EXIT
F="-std=c++17 -Wall -Wextra -Werror -pthread"
bad=0
fail() { echo "FAIL CORE-HOOKS: $*"; bad=$((bad + 1)); }
has() { case "$1" in *"$2"*) return 0;; esac; return 1; }
[ -f "$SRC" ] || { echo "FAIL CORE-HOOKS: $SRC does not exist"; exit 1; }

# ------------------------------------------------------------------ S1 S2 S3: the source
CORE=$S/src/one/core; OPT=$S/src/one/opt
[ ! -e "$CORE/one_stream.hpp" ] || fail "S1: engine/src/one/core/one_stream.hpp is still a core file (R2 of ONE.sh wants it in each of the 3 lists; Inkling2 and Qwen4 only include it)"
[ -f "$OPT/one_stream.hpp" ] || fail "S1: engine/src/one/opt/one_stream.hpp does not exist (the plan row 43: one_stream.hpp goes to one/opt)"
grep -q '^#include "../one/opt/one_stream.hpp"' "$S/src/inkling2/ink_one_rows.hpp" || fail "S1: inkling2/ink_one_rows.hpp does not include ../one/opt/one_stream.hpp"
[ "$(grep -rl 'one_stream' "$S/src/qwen4" 2> /dev/null | wc -l)" = 0 ] || fail "S1: a Qwen4 file names one_stream (Qwen4 has 0 calls of the route: the include in qwen4_one_hub.hpp is a dead include, GAPS-15dec-r0.md:93): $(grep -rl 'one_stream' "$S/src/qwen4" | head -2 | tr '\n' ' ')"
old=$(grep -rn 'one/core/one_stream.hpp' "$S/src" 2> /dev/null | grep -v '^[^:]*:[0-9]*:\s*//' | head -3)
[ -z "$old" ] || fail "S1: a file of engine/src still names the old path one/core/one_stream.hpp: $old"
if [ -f "$OPT/one_stream.hpp" ]; then
    grep -q '^#include "../core/one_core.hpp"' "$OPT/one_stream.hpp" && grep -q '^#include "../core/one_place.hpp"' "$OPT/one_stream.hpp" || fail "S1: opt/one_stream.hpp must reach one_core.hpp and one_place.hpp as ../core/..."
fi

[ ! -e "$CORE/one_reader_none.hpp" ] || fail "S2: engine/src/one/core/one_reader_none.hpp is still a core file (only DeepSeek includes it: the lists of Inkling2 and Qwen4 cannot name it)"
[ -f "$S/src/dsv41/ds4_reader_none.hpp" ] || fail "S2: engine/src/dsv41/ds4_reader_none.hpp does not exist"
[ "$(grep -c 'ds4_reader_none.hpp"' "$S/src/dsv41/ds4_one_seam.hpp")" = 1 ] || fail "S2: dsv41/ds4_one_seam.hpp must include ds4_reader_none.hpp one time"
n=$(grep -rln 'one_reader_none' "$S/src" 2> /dev/null | grep -v '/dsv41/' | wc -l)
[ "$n" = 0 ] || fail "S2: a file outside the DeepSeek folder names one_reader_none: $(grep -rln 'one_reader_none' "$S/src" | grep -v '/dsv41/' | head -3 | tr '\n' ' ')"

[ "$(grep -c 'vram_guard_start(' "$SRC")" = 1 ] || fail "S3: one_main.cpp must call vram_guard_start one time (it has $(grep -c 'vram_guard_start(' "$SRC") calls)"
grep -q '^#include "core/one_vram_guard.hpp"' "$SRC" || fail "S3: one_main.cpp does not include core/one_vram_guard.hpp"
python3 -I -B - "$SRC" <<'PY' || fail "S3: the call of vram_guard_start is not at the end of open_card (after slots.open, before the lambda close_model)"
import sys
t = open(sys.argv[1], encoding="utf-8").read()
a = t.find("auto open_card = [&](const ModelSpec& sp) {")
b = t.find("auto close_model = [&]() {")
c = t.find("vram_guard_start(")
d = t.rfind("slots.open(fam", a, b)
if min(a, b, c, d) < 0 or not (d < c < b):
    print("open_card %d slots.open %d vram_guard_start %d close_model %d" % (a, d, c, b)); sys.exit(1)
PY
python3 -I -B - "$S/src/dsv41/ds4_main.cpp" "$S/src/inkling2/cuda/ink_cuda_backend.cu" <<'PY' || fail "S3: a family still starts the guard directly (only one_main.cpp starts it)"
import sys
for path in sys.argv[1:]:
    L = open(path, encoding="utf-8").read().split("\n")
    k = [i for i, l in enumerate(L) if "vram_guard_start_cuda(" in l]
    if len(k) != 0:
        print("%s: %d calls (expected 0)" % (path, len(k))); sys.exit(1)
PY
[ "$(grep -rl 'vram_guard_start' "$S/src/qwen4" 2> /dev/null | wc -l)" = 0 ] || fail "S3: a Qwen4 file calls vram_guard_start (the one main starts the guard for Qwen4)"

# ------------------------------------------------------------------ V1 to V6: the run (the form of e2/MAIN.sh: the real one_main.cpp and the toy family)
MAINSH=$S/tests/one/e2/MAIN.sh
eval "$(sed -n '/^mk() {/,/^}/p' "$MAINSH")"
type mk > /dev/null 2>&1 || { fail "V: the function mk of e2/MAIN.sh is not found"; echo "FAIL CORE-HOOKS: $bad case(s) failed"; exit 1; }
cat > "$O/toy_tu.cpp" <<'CPP'
// The toy family (the file of unit E2 MAIN) with 2 wrappers that this test sets: the card read of the family (TOY_FREE_MIB from the call number TOY_FROM; TOY_DEVFAIL: only the call
// with that number fails) and, at the end of the process, one line with the advice of the guard that the main started (TOY_ADVICE=1).
#define strata_one_dev_read toy_dev_read_base
#include "toy_family.hpp"
#undef strata_one_dev_read
#include "strata/core/vmm.hpp"
#include "core/one_vram_guard.hpp"
#include <cstdlib>
namespace { int g_calls = 0; }
bool strata_one_dev_read(one_admit::AdmitIn* in, int64_t* pool_room_b, std::string* why) {
    ++g_calls;
    const bool ok = toy_dev_read_base(in, pool_room_b, why);
    const char* from = std::getenv("TOY_FROM");
    const char* mib = std::getenv("TOY_FREE_MIB");
    if (mib != nullptr && from != nullptr && g_calls >= std::atoi(from)) { in->free_b = (int64_t) std::atoll(mib) * 1048576; in->v_clean_b = in->free_b; }
    const char* fail = std::getenv("TOY_DEVFAIL");
    if (fail != nullptr && g_calls == std::atoi(fail)) { if (why != nullptr) *why = "toy: the card read fails"; return false; }
    if (std::getenv("TOY_COUNT") != nullptr) std::fprintf(stderr, "TOYDEVREAD %d\n", g_calls);
    return ok;
}
namespace {
struct Adv { Adv() { (void) strata::one::vg::vram_guard(); if (std::getenv("TOY_ADVICE") != nullptr) std::atexit([] {
    const strata::one::vg::VramAdvice a = strata::one::vg::vram_guard().poll_now();
    std::fprintf(stderr, "VGADVICE enabled=%d kind=%d bytes=%llu total=%llu\n", strata::one::vg::vram_guard().enabled() ? 1 : 0, a.kind, (unsigned long long) a.bytes, (unsigned long long) a.snap.driver_total);
}); } } g_adv;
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
if ! g++ $F -I "$S/src/one" -I "$S/src" -I "$S/include" -I "$S/tests/one/e2" "$SRC" "$O/toy_tu.cpp" -o "$O/one_main_toy" 2> "$O/build.txt"; then
    head -12 "$O/build.txt"
    fail "V: one_main.cpp with the toy family does not build"
    echo "FAIL CORE-HOOKS: $bad case(s) failed"; exit 1
fi
run() {   # $1 = the folder (mk); the rest of the arguments: the NAME=value pairs of the environment. stdin = the lines. Sets RC, OUT, ERR.
    local dir=$1; shift
    RC=0
    env -i STRATA_ONE_PROFILE="$dir/profile.txt" STRATA_ONE_PC="$dir/pc.txt" STRATA_ONE_PAIR="$dir/pair.txt" "$@" "$O/one_main_toy" --model "$dir/m.bin" --model-facts "$dir/facts.txt" > "$dir/out.txt" 2> "$dir/err.txt" || RC=$?
    OUT=$(cat "$dir/out.txt"); ERR=$(cat "$dir/err.txt")
}
state() { printf '%s\n' "$ERR" | grep '^\[one-core\] STATE' | tail -1; }
grp() { state | grep -o '"vram_guard":{[^}]*}'; }
mk "$O/a" "" ""
printf 'QUIT\n' > "$O/in.txt"
BAND="STRATA_ONE_VRAM_LOW_MIB=256 STRATA_ONE_VRAM_HIGH_MIB=1024"

run "$O/a" TOY_X=1 < "$O/in.txt"
[ "$RC" = 0 ] || fail "V1: the run with the switch unset ends with exit $RC: $ERR"
[ -n "$(state)" ] || fail "V1: no STATE line at the exit: $ERR"
[ -z "$(grp)" ] || fail "V1: the switch is unset and STATE holds a group vram_guard: $(grp)"

run "$O/a" STRATA_ONE_VRAM_GUARD=1 $BAND < "$O/in.txt"
[ "$RC" = 0 ] || fail "V2: the run with the guard on ends with exit $RC: $ERR"
G=$(grp)
for kv in '"via":"one"' '"engine":"one"' '"on":"1"' '"status":"driver"' '"low_mib":"256"' '"high_mib":"1024"'; do
    has "$G" "$kv" || fail "V2: the group vram_guard lacks $kv (the one main did not start the guard, or it gave the wrong state): [$G]"
done

run "$O/a" STRATA_ONE_VRAM_GUARD=0 < "$O/in.txt"
[ "$RC" = 0 ] || fail "V3: the run with the guard off ends with exit $RC: $ERR"
G=$(grp)
{ has "$G" '"on":"0"' && ! has "$G" '"status"'; } || fail "V3: with =0 the group must hold on 0 and no status: [$G]"

# The card reads of a run with the input QUIT: the read of the start, the read of open_card, then the guard. The guard is the last read (this test proves it: only that read gives "no source").
run "$O/a" STRATA_ONE_VRAM_GUARD=0 TOY_COUNT=1 < "$O/in.txt"
N0=$(printf '%s\n' "$ERR" | grep -c '^TOYDEVREAD')
run "$O/a" STRATA_ONE_VRAM_GUARD=1 $BAND TOY_COUNT=1 < "$O/in.txt"
NREAD=$(printf '%s\n' "$ERR" | grep -c '^TOYDEVREAD')
[ "$NREAD" = "$((N0 + 1))" ] || fail "V4: the run with the guard off made $N0 card reads and the run with the guard on made $NREAD (the guard must make exactly one more)"
run "$O/a" STRATA_ONE_VRAM_GUARD=1 $BAND TOY_DEVFAIL="$NREAD" < "$O/in.txt"
[ "$RC" = 0 ] || fail "V4: the guard could not read the card and the engine ended with exit $RC (the guard must never stop the engine): $ERR"
G=$(grp)
has "$G" '"status":"no source' || fail "V4: the group must say that the guard has no source: [$G]"

run "$O/a" STRATA_ONE_VRAM_GUARD=1 $BAND TOY_ADVICE=1 TOY_FROM="$NREAD" TOY_FREE_MIB=100 < "$O/in.txt"
[ "$RC" = 0 ] || fail "V5: the run with 100 MiB free ends with exit $RC: $ERR"
has "$ERR" "VGADVICE enabled=1 kind=1 bytes=566231040 total=16777216000" || fail "V5: with 100 MiB free (LOW 256, HIGH 1024, the card total is the row pc.gpu.vram_mib 16000 MiB) the guard must advise SHED (kind 1) of 540 MiB = 566231040 bytes, total 16777216000: $(printf '%s\n' "$ERR" | grep VGADVICE)"
run "$O/a" STRATA_ONE_VRAM_GUARD=1 $BAND TOY_ADVICE=1 < "$O/in.txt"
has "$ERR" "VGADVICE enabled=1 kind=0 bytes=0 total=16777216000" || fail "V5: with 15000 MiB free the guard must advise nothing (kind 0): $(printf '%s\n' "$ERR" | grep VGADVICE)"

# V7: a card that is full (0 MiB free) and a PC with no row pc.gpu.vram_mib: the guard still starts (the total is never 0) and advises SHED
mk "$O/nv" "" ""; grep -v '^pc.gpu.vram_mib ' "$O/nv/pc.txt" > "$O/nv/pc.tmp"; mv "$O/nv/pc.tmp" "$O/nv/pc.txt"
run "$O/nv" STRATA_ONE_VRAM_GUARD=1 $BAND TOY_ADVICE=1 TOY_FROM="$NREAD" TOY_FREE_MIB=0 < "$O/in.txt"
{ [ "$RC" = 0 ] && has "$ERR" "VGADVICE enabled=1 kind=1"; } || fail "V7: a full card (0 MiB free) with no row pc.gpu.vram_mib must start the guard and advise SHED: rc $RC $(printf '%s\n' "$ERR" | grep -E 'VGADVICE|one-fault' | head -3)"

# V8: a family that answers true with a negative free value (the field is -1 when the family does not know it): the guard has no source; it never reads that value as a huge number of bytes
run "$O/a" STRATA_ONE_VRAM_GUARD=1 $BAND TOY_FROM="$NREAD" TOY_FREE_MIB=-1 < "$O/in.txt"
G=$(grp)
{ [ "$RC" = 0 ] && has "$G" '"status":"no source'; } || fail "V8: a card read with a negative free value must give the status no source (exit 0): rc $RC [$G]"

run "$O/a" STRATA_ONE_VRAM_GUARD=2 < "$O/in.txt"
{ [ "$RC" = 2 ] && has "$ERR" "STRATA_ONE_VRAM_GUARD"; } || fail "V6: STRATA_ONE_VRAM_GUARD=2 must exit 2 and name the switch: rc $RC $ERR"

if [ "$bad" != 0 ]; then echo "FAIL CORE-HOOKS: $bad case(s) failed"; exit 1; fi
echo "PASS CORE-HOOKS"
