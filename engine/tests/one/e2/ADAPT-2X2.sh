#!/bin/bash
# ADAPT-2X2.sh - unit U-ADAPT-TEST: host test that the planners of the one core are ADAPTIVE. ASD-STE100.
# Orders of Mo, 15 Dec 2026: "Levers need to work adaptively for different models and hardware pcs" and "Not hardcoded".
# Source: desk/qwen4/plan/reviews/ADAPT-AUDIT-r0.md section 3.3. Needs g++ only (no CUDA, no model file, no box, no card): tests/one/stub/cuda_runtime.h stands in for the CUDA types.
# What it does: it builds tests/one/adapt_2x2_test.cpp and runs it. The test writes 2 PC fixtures and 2 model fixtures (invented primes) into a scratch folder and feeds the 4 pairs
# through the real profile, the real resolver and the real planner functions (huge pin cap, store cap, reserve, route, pxc, lane threads, chain depth, tree cost, VRAM guard, graph host, experts a word).
# A case with an owed tag (a unit id) fails today: the test prints "OWED <case> <unit>" and the run goes on. An owed case that passes is "STALE OWED <case>: remove the tag" and the run fails.
# Argument --strict: each owed case counts as a FAIL (the real red list, exit 1). Without it the run prints "PASS ADAPT-2X2" and exits 0. No environment variable switches it.
# Run from any folder in WSL or Linux.
set -e
D=$(cd "$(dirname "$0")" && pwd)
S=$(cd "$D/../../.." && pwd)            # the engine folder
C=$S/src/one/core
P=$S/src/one/opt
O=${TMPDIR:-/tmp}/one_adapt_2x2.$$
mkdir -p "$O"; trap 'rm -rf "$O"' EXIT
F="-std=c++17 -Wall -Wextra -Werror -pthread"

g++ $F -I "$S/tests/one/stub" -I "$S/src" -I "$S/include" -I "$C" -I "$P" "$D/../adapt_2x2_test.cpp" -o "$O/adapt_2x2_test"
"$O/adapt_2x2_test" "$O/work" "$S/data/one" "$@"
echo "PASS ADAPT-2X2"
