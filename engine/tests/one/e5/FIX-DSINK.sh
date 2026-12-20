#!/usr/bin/env bash
# FIX-DSINK.sh - host regression tests for FIX-DSINK DeepSeek items after 08:22 EST merge of 2373d14a
# (opt-in reserve slack/ZC stage rows, DeepSeek ParkPort, read_chunk YOCO; item 4 -> h-fixq4t3b, item 5 -> h-fixink). ASD-STE100.
# Needs g++ only (no CUDA, no model file, no box, no card). Prints PASS FIX-DSINK and exits 0.
set -eu
D=$(cd "$(dirname "$0")" && pwd)
S=$(cd "$D/../../.." && pwd)
O=$(mktemp -d "${TMPDIR:-$HOME}/.fix_dsink.XXXXXX")
trap 'rm -rf "$O"' EXIT

g++ -std=c++17 -O0 -Wall -Wextra -Werror -pthread -Wno-unknown-pragmas \
    -I "$S/src/one/core" -I "$S/src/dsv41" -I "$S/src" -I "$S/include" \
    "$D/fix_dsink_test.cpp" -o "$O/fix_dsink_test"
"$O/fix_dsink_test" "$S" "$O"
echo "PASS FIX-DSINK"
