#!/usr/bin/env bash
# DSPARK-PARK.sh - host test: an oversize conversation state is copied off the card one time when a file covers it. ASD-STE100.
# Needs g++ only. Prints PASS DSPARK-PARK and exits 0.
# Part 1: dspark_park_test.cpp (the ParkStore). Part 2: the 2 call sites that send the row pair.park.oversize_keep to the core, run as behavior (S2 ITEM park, DSPARK nit 2).
set -eu
D=$(cd "$(dirname "$0")" && pwd)
S=$(cd "$D/../../.." && pwd)
O=$(mktemp -d "${TMPDIR:-$HOME}/.dspark_park.XXXXXX")
trap 'rm -rf "$O"' EXIT
g++ -std=c++17 -O0 -Wall -Wextra -Werror -pthread -Wno-unknown-pragmas \
    -I "$S/src/one/core" -I "$S/src" -I "$S/include" \
    "$D/dspark_park_test.cpp" -o "$O/dspark_park_test"
"$O/dspark_park_test" "$O"

# PART 2 (behavior, S2 ITEM park): the 2 call sites that send the row pair.park.oversize_keep to the core. Each case sets the row to 7 and reads the cap that the park store holds.
# A call site that does not send the row leaves the store default 64, and the case fails.
#   site 1: ds4_one_seam.hpp bind_keep (dspark_row_seam_test.cpp: the real Seam over a fake DeepSeek model, the family serve_bind with a real Keep and Draft)
#   site 2: one_main.cpp (dspark_row_main_test.cpp: the real one main with the toy family, a spy on serve_bind reads keep.park after the main started it)
# Site 2 cannot be read in the seam case: the seam starts the store a second time with its own config. So the 2 sites have 2 separate cases.
CXX="nice -n 19 g++ -std=c++17 -O0 -Wall -Wextra -Werror -Wno-unknown-pragmas -Wno-format-truncation -pthread"
pfail() { echo "FAIL DSPARK-PARK call site: $*"; exit 1; }
$CXX -I "$S/src/dsv41" -I "$S/src/one" -I "$S/src" -I "$S/include" "$D/dspark_row_seam_test.cpp" -o "$O/dspark_row_seam_test" || pfail "the seam case does not compile"
"$O/dspark_row_seam_test" || pfail "ds4_one_seam.hpp does not send the row pair.park.oversize_keep to the park store (see the FAIL line above)"

$CXX -I "$S/src/one" -I "$S/src" -I "$S/include" -I "$S/tests/one" "$S/src/one/one_main.cpp" "$D/dspark_row_main_test.cpp" -o "$O/dspark_row_main_test" || pfail "the main case does not compile"
mkdir -p "$O/pm"
printf 'FORM|one-profile-1\nFAMILY|dense|m.num_hidden_layers>0\n' > "$O/pm/profile.txt"
printf 'pc.gpu.vram_mib 16000\ngpu.alloc_gran_mib 8\ngpu.reserve_boot_mib 64\n' > "$O/pm/pc.txt"
cat > "$O/pm/pair.txt" <<'EOF'
reserve.base_mib 88
reserve.slot_mib 160
reserve.graph_cap_slots 2
reserve.ctx_base_tok 32768
reserve.ctx_step_mib 0
reserve.swap_guard_mib 16
max_slots 1
serve.max_ctx 256
serve.seed 42
kv.align_tokens 16
kv_fmt_min_ctx 100000
pair.serve.top_k_cap 128
pair.serve.finite_stride 67
pair.serve.loop_min_len 96
pair.serve.loop_max_period 32
pair.serve.loop_short_period 4
pair.serve.loop_short_reps 24
pair.serve.loop_long_reps 10
pair.serve.top_k_default 64
pair.serve.last_n_default 64
pair.park.oversize_keep 7
EOF
cat > "$O/pm/facts.txt" <<'EOF'
arch toy
num_hidden_layers 4
hidden_size 8
vocab 16
eos_token_id 15
toy.width 3
reserve.m_solo 4
reserve.m_forest_cap 8
reserve.t1_stage_mib 33
reserve.kv_move_visit_kb 3.0
reserve.drafter_slot_mib 0
reserve.drafter_kv_step_mib 0
EOF
RC=0
printf 'QUIT\n' | env -i STRATA_ONE_PROFILE="$O/pm/profile.txt" STRATA_ONE_PC="$O/pm/pc.txt" STRATA_ONE_PAIR="$O/pm/pair.txt" TOY_BIND=1 \
    "$O/dspark_row_main_test" --model "$O/pm/m.bin" --model-facts "$O/pm/facts.txt" --max-slots 1 > "$O/pm/out.txt" 2> "$O/pm/err.txt" || RC=$?
[ "$RC" = 0 ] || { tail -5 "$O/pm/err.txt"; pfail "the one main with the toy family ended with rc $RC"; }
grep -qx 'PARKROW_MAIN cap=7' "$O/pm/out.txt" || pfail "one_main.cpp does not send the row pair.park.oversize_keep (7) to the park store: $(grep PARKROW_MAIN "$O/pm/out.txt" || echo 'no PARKROW_MAIN line')"
echo "PASS DSPARK-PARK call sites: ds4_one_seam.hpp and one_main.cpp send the row to the park store (behavior)"
echo "PASS DSPARK-PARK"
