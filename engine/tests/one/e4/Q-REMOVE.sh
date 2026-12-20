#!/bin/bash
# Q-REMOVE.sh - E4 unit Q-REMOVE: the target strata-qwen4 is the ONE main (src/one/one_main.cpp) with the Qwen4 family, and src/qwen4 holds no old body. ASD-STE100.
# Design: desk/qwen4/plan/e1/ONE-PAGE-CORE-DESIGN.md section 6 row Q-REMOVE. Delete lists: e1/C5.md section 5, e1/C1.md section 3.3, rulings/ESC-Q-EXP.md section 6,
# rulings/ESC-Q-MEM.md (Q-REMOVE line), rulings/RULING-TRACE-ONE.md (the pick recorder stays), reviews/E4-Q-STEP-r0.md section 8.
# Needs g++ and python3 only (no CUDA, no card, no model, no box). The card compile and link is coord-tools-14dec/cuda_build.sh, not this script.
#   A (target)  the add_executable(strata-qwen4 ..) command of src/qwen4/CMakeLists.txt names one/one_main.cpp and core/vmm.cpp (the VMM calls of the core pool) and no other .cpp.
#   B (delete)  the files of the old bodies are not there. The 14 row texts of unit X-ROWS (E5-R3-Q4-*, E5-R4-01..04) stand in no file of src/qwen4, comments too (the rows are text tests);
#               the other names of the delete lists stand in no code of src/qwen4 (comments are cut).
#   C (link)    the host form of that target: the .cpp files of that command (not vmm.cpp: it is CUDA code) and every src/qwen4/*.cu (the list of cuda_build.sh) with the CUDA stub.
#               Each symbol of the project that no object defines is a kernel of the kernel libraries or a VMM call. main and the 3 family symbols stand one time each.
#   D (run)     that program with --check and the real Qwen4 data files: exit 0 and the STATE group main of the one main (paged 1, experts 1, chain 1, kv_pos_b 22528).
# ONE_QREM_CML (default src/qwen4/CMakeLists.txt): the CMake file under test; the failing-first run points it at the file before the change.
set -u
D=$(cd "$(dirname "$0")" && pwd)
S=$(cd "$D/../../.." && pwd)
Q=$S/src/qwen4
CML=${ONE_QREM_CML:-$Q/CMakeLists.txt}
O=$(mktemp -d "${TMPDIR:-/tmp}/q_remove.XXXXXX") || exit 1
trap 'rm -rf "$O"' EXIT
bad=0
nope() { echo "FAIL Q-REMOVE $*"; bad=$((bad + 1)); }
fail() { echo "FAIL Q-REMOVE $*"; exit 1; }

# ---- A: the target --------------------------------------------------------------------------------------------------------------------------------------------
python3 -I -B - "$CML" > "$O/target.txt" <<'PY' || fail "A: $CML has no add_executable(strata-qwen4 ..) command"
import re, sys
t = "\n".join(l.split("#")[0] for l in open(sys.argv[1], encoding="utf-8").read().split("\n"))
m = re.findall(r"add_executable\(\s*strata-qwen4\s+([^)]*)\)", t)
if len(m) != 1:
    sys.exit(1)
for w in m[0].split():
    print(w.strip('"'))
PY
CPP=()
while read -r w; do
    case "$w" in
        '${STRATA_QWEN4_CARD_SOURCES}') ;;
        *.cpp) CPP+=("$(printf '%s' "$w" | sed "s#\${CMAKE_CURRENT_SOURCE_DIR}#$Q#; s#\${CMAKE_SOURCE_DIR}#$S#")") ;;
        *) nope "A: the target names '$w' (a .cpp file or \${STRATA_QWEN4_CARD_SOURCES} only)" ;;
    esac
done < "$O/target.txt"
grep -qx '\${STRATA_QWEN4_CARD_SOURCES}' "$O/target.txt" || nope "A: the target does not take the card sources of the family"
NAMES=$(for f in "${CPP[@]}"; do realpath -m --relative-to="$S/src" "$f"; done | sort | tr '\n' ' ')
if [ "$NAMES" = "core/vmm.cpp one/one_main.cpp " ]; then echo "Q-REMOVE A: strata-qwen4 = one/one_main.cpp + core/vmm.cpp + the card sources of the family"
else nope "A: the .cpp files of strata-qwen4 are [$NAMES], not [core/vmm.cpp one/one_main.cpp ]"; fi

# ---- B: the delete list -----------------------------------------------------------------------------------------------------------------------------------------
gone=0
for f in main.cpp qwen4_serve.cpp qwen4_moe_place.cuh qwen4_startup.hpp qwen4_graph.hpp qwen4_trace_dev.cu qwen4_trace_dev.cuh; do
    if [ -e "$Q/$f" ]; then nope "B: the file src/qwen4/$f is there"; else gone=$((gone + 1)); fi
done
python3 -I -B - "$Q" > "$O/texts.txt" <<'PY'
import glob, os, re, sys
# ROWS: the texts of the rows E5-R3-Q4-* and E5-R4-01..04 of unit X-ROWS (the whole file); OLD: the other names of the delete lists (the code)
ROWS = ["class Qwen4Sched", "class Qwen4KvPool", "qwen4_http_serve", "int main(", "inline bool graph_from_env(", "class ExpertMover", "class Qwen4MtpPort {",
       "inline std::string state_json(", "struct SchedCfg {", "struct SchedStats {", "class Qwen4SchedServer :", "struct State {", "void* capture_trunk_graph(",
       "inline std::string head_mem_state_json("]
OLD = ["plan_batch(", "Qwen4BatchStep", "expert_union(", "qwen4_admit_request", "qwen4_reserve_bytes", "sched_table(", "sched_start(", "BatchRunner", "DraftSource",
       "plan_arenas", "ArenaPlan", "MoverCfg", "expert_body_bytes", "qwen4_moe_place", "alloc_pinned", "link_addr", "kv_dev_", "KvDevice", "KvSwitches",
       "Qwen4MtpPort", "CommitOps", "mtp_best_depth", "mtp_d_fit", "inline int register_all(", "inline L::Lane* init_pool(", "pcore_list", "sc_iq",
       "struct T6", "start_or_exit", "DevTimer", "pick_count(", "trunk_startup"]
n = 0
for p in sorted(glob.glob(os.path.join(sys.argv[1], "**", "*"), recursive=True)):
    if not os.path.isfile(p) or not p.endswith((".hpp", ".cu", ".cuh", ".cpp", ".h")):
        continue
    raw = open(p, encoding="utf-8").read()
    code = "\n".join(l.split("//")[0] for l in raw.split("\n"))
    for t, text in [(t, raw) for t in ROWS] + [(t, code) for t in OLD]:
        if t in text:
            print("%s holds '%s'" % (os.path.basename(p), t))
            n += 1
print("TEXTS %d of %d" % (n, len(ROWS) + len(OLD)))
PY
if grep -q '^TEXTS 0 of ' "$O/texts.txt"; then echo "Q-REMOVE B: $gone old files are gone; no old body in src/qwen4 ($(tail -1 "$O/texts.txt" | awk '{print $4}') texts)"
else while read -r l; do nope "B: $l"; done < <(grep -v '^TEXTS ' "$O/texts.txt"); fi

# ---- C: the host link of the target ------------------------------------------------------------------------------------------------------------------------------
mkdir -p "$O/stub" "$O/obj"
cat > "$O/stub/cuda_runtime.h" <<STUB
// the desk stub of the card header and the 4 calls of qwen4_family_step.cu that it does not declare (the overlay of tests/one/e4/Q-STEP.sh case K)
#pragma once
#include "$S/tests/one/b3b4cuda/syntax/cuda_runtime.h"
inline cudaError_t cudaMemGetInfo(size_t* free_b, size_t* total_b) { *free_b = 0; *total_b = 0; return cudaSuccess; }
inline cudaError_t cudaStreamCreate(cudaStream_t* s) { *s = nullptr; return cudaSuccess; }
inline cudaError_t cudaStreamDestroy(cudaStream_t) { return cudaSuccess; }
inline cudaError_t cudaMemsetAsync(void*, int, size_t, cudaStream_t) { return cudaSuccess; }
STUB
INC=(-I "$O/stub" -I "$S/src" -I "$S/include" -I "$S/src/one" -I "$S/tests/one/b3b4cuda/syntax")
n=0
for f in "$Q"/*.cu; do
    b=$(basename "$f" .cu)
    if grep -q '<<<' <(sed 's#//.*$##' "$f"); then   # a file with kernel launches: the launch shim and the thread emulator (tests/one/b3b4cuda/run_emu.sh)
        python3 -I -B "$S/tests/one/b3b3cuda/shim_launch.py" "$f" "$O/obj/$b.shim.cpp" > /dev/null || fail "C: shim_launch.py $b.cu"
        g++ -std=c++20 -c -w -ffp-contract=off -pthread -I "$S/tests/one/b3b4cuda" -I "$S/tests/one/b3b3cuda" -I "$S/include" -I "$S/src" "$O/obj/$b.shim.cpp" -o "$O/obj/$b.o" 2> "$O/$b.err" || fail "C: the host compile of $b.cu: $(grep -m3 error "$O/$b.err")"
    else
        g++ -std=c++17 -c -w -x c++ "${INC[@]}" "$f" -o "$O/obj/$b.o" 2> "$O/$b.err" || fail "C: the host compile of $b.cu: $(grep -m3 error "$O/$b.err")"
    fi
    n=$((n + 1))
done
for f in "${CPP[@]}"; do
    case "$f" in */core/vmm.cpp) continue ;; esac
    b=$(basename "$f" .cpp)
    g++ -std=c++17 -c -w -pthread "${INC[@]}" "$f" -o "$O/obj/cpp_$b.o" 2> "$O/$b.err" || fail "C: the host compile of $b.cpp: $(grep -m3 error "$O/$b.err")"
done
g++ -pthread -Wl,--unresolved-symbols=ignore-all "$O"/obj/*.o -o "$O/strata-qwen4" 2> "$O/link.err" || fail "C: the host link: $(head -5 "$O/link.err")"
nm -C "$O"/obj/*.o | sed -n 's/^ *U //p' | sort -u > "$O/undef.txt"
nm -C "$O"/obj/*.o | sed -n 's/^[0-9a-f]* [A-TV-Zuvw] //p' | sort -u > "$O/def.txt"
MISS=$(comm -23 "$O/undef.txt" "$O/def.txt" | grep -E 'qwen4|strata|one_' | grep -vE '^(strata::kernels::|strata::core::Vmm|strata::core::vmm_)')
[ -z "$MISS" ] || nope "C: symbols of the project that no object defines: $(printf '%s' "$MISS" | head -5 | tr '\n' ';')"
once() {   # $1 = the start of a demangled symbol name
    local c
    c=$(nm -C "$O"/obj/*.o | grep -cE "^[0-9a-f]+ T $1")
    [ "$c" = 1 ] || nope "C: the symbol '$1' is defined $c times (must be 1)"
}
once 'main$'
once 'strata_one_main\('
once 'strata_one_family\(\)'
once 'strata_one_open_reader\('
once 'strata_one_dev_read\('
[ "$bad" = 0 ] && echo "Q-REMOVE C: $n .cu files and one_main.cpp link; main and the 3 family symbols one time each; only kernel library and VMM symbols stay open"

# ---- D: the program ---------------------------------------------------------------------------------------------------------------------------------------------
printf 'pc.gpu.vram_mib 16000\ngpu.alloc_gran_mib 8\ngpu.reserve_boot_mib 64\n' > "$O/pc.txt"   # a toy PC record (the form of tests/one/e4/Q-FAM.sh)
RC=0
env -i STRATA_ONE_LANE=off STRATA_ONE_PROFILE="$S/data/one/one-profile.txt" STRATA_ONE_PC="$O/pc.txt" STRATA_ONE_PAIR="$S/data/one/pair-msi-stealth16-a1vig-q4.txt" \
    "$O/strata-qwen4" --model "$O/no-model.gguf" --model-facts "$Q/gen/qwen4.model-facts.txt" --max-slots 1 --max-context 32768 --check > "$O/check.out" 2> "$O/check.err" || RC=$?
STATE=$(grep -h '"tp":"STATE"' "$O/check.out")
if [ "$RC" = 0 ] && [[ "$STATE" == *'"main":{"via":"one",'* ]] && [[ "$STATE" == *'"paged":"1",'* ]] && [[ "$STATE" == *'"kv_pos_b":"22528",'* ]] && [[ "$STATE" == *'"experts":"1","chain":"1"'* ]]; then
    echo "Q-REMOVE D: --check exit 0 through the one main: paged 1, kv_pos_b 22528, experts 1, chain 1"
else
    nope "D: --check exit $RC, STATE: ${STATE:0:400} $(grep -m2 -E 'one-fault|usage' "$O/check.err")"
fi

[ "$bad" = 0 ] || { echo "FAIL Q-REMOVE: $bad checks"; exit 1; }
echo "PASS Q-REMOVE"
