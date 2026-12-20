#!/usr/bin/env bash
# engine/tests/one/e4/Q4HOT.sh - unit Q4HOT (review MERGE-REVIEW-18DEC-r0 ranks 19 and 35). ASD-STE100.
# Host test of the new core parts: tier::FlowState::reset (core/one_tier.hpp) and serve::park_auto_ram_mib (core/one_park.hpp).
# The reuse of the Qwen4 scratch is in e4/Q4-FLOW.sh case B. The sync of a burst of KV block copies is in e2/KEEP.sh (sync_cnt).
# Done-test: this script prints "PASS Q4HOT" and exits 0. It needs g++ only. No CUDA, no card, no box.
set -u
D=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
E=$(cd "$D/../../.." && pwd)
mkdir -p "$HOME/scratch"
T=$(mktemp -d "${Q4HOT_TMP:-$HOME/scratch}/.q4hot.XXXXXX")
trap 'rm -rf "$T"' EXIT
fail() { echo "FAIL Q4HOT: $*"; exit 1; }
nice -n 19 g++ -std=c++17 -pthread -Wall -Wextra -Werror -O1 -I "$E/src/one" -I "$E/src" -I "$E/include" "$D/q4hot_test.cpp" -o "$T/t" 2> "$T/build.err" || { head -30 "$T/build.err"; fail "the test program does not build"; }
"$T/t" || fail "the test program did not pass"
echo "PASS Q4HOT"
