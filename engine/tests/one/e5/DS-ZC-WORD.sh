#!/bin/bash
# DS-ZC-WORD.sh - unit DS-ZC-FIX (16 Dec 2026). ASD-STE100. The copy word of the core pick stage (one_stage::PickWord, one_stage_ring.hpp) has the layout of
# CUDA uint4 (16 bytes, align 16, x y z w), pick_copy_part takes the word type (the card kernel gives uint4), and the 64 x 256 share copies the bytes of the parent.
# Needs g++ only. It writes no file of the tree. Prints PASS DS-ZC-WORD and exits 0, or the fault and exits 1.
set -u
D=$(cd "$(dirname "$0")" && pwd)
S=$(cd "$D/../../.." && pwd)
O=$(mktemp -d "${TMPDIR:-/tmp}/ds_zc_word.XXXXXX") || exit 2
trap 'rm -rf "$O"' EXIT
nice -n 19 g++ -std=c++17 -Wall -Wextra -Werror -O1 -I "$S/src" "$D/ds_zc_word_test.cpp" -o "$O/t" 2> "$O/err" || { head -5 "$O/err"; echo "FAIL DS-ZC-WORD: the test does not build"; exit 1; }
"$O/t" || { echo "FAIL DS-ZC-WORD"; exit 1; }
grep -q 'pick_copy_part<uint4>(' "$S/src/one/opt/one_stage_pick.cuh" || { echo "FAIL DS-ZC-WORD: the card kernel does not copy with uint4"; exit 1; }
echo "PASS DS-ZC-WORD"
