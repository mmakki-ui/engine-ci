#!/usr/bin/env bash
# Host-only driver stub. Exercise the real probe and row reader without loading CUDA.
set -eu
D=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
E=$(cd "$D/../../.." && pwd)
export TMPDIR="${TMPDIR:-$HOME/scratch}"
mkdir -p "$TMPDIR"
T=$(mktemp -d "$TMPDIR/parkcopy.XXXXXX")
trap 'rm -rf "$T"' EXIT
g++ -std=c++17 -Wall -Wextra -Werror -pthread -ffunction-sections -fdata-sections \
    -I "$E/src/one" -I "$E/src" -I "$E/include" "$D/parkcopy_test.cpp" \
    -Wl,--gc-sections,--wrap=dlopen,--wrap=dlsym -o "$T/test"
"$T/test"
