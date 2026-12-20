#!/bin/bash
# ds4_pc_floor.sh [WORK] - DS-SMOKE-DIAG (14 Dec 2026). ASD-STE100. Host only (g++, python3; no card). The last line is PASS ds4_pc_floor.
# Box job ds-smoke-dsb1-1 (14 Dec, exit 7): strata-dsv41 of 1ac7827 stopped at the start with
#   [one-fault] one-params: owner.min_avail_ram_gb missing: stop (exit 2)
# Cause: da239e1 (U-B3a-3, B0-13) removed the literal floor of one_params.hpp. The row was never added to the PC data of record
# (tools/one/calib/kit/lane_map.json "owner_rows"), so no PC file holds it.
# This test writes a PC file with the owner rows of the data of record (the writer of "one_calib.py pc") and runs the DeepSeek start path.
set -eu
D=$(cd "$(dirname "$0")" && pwd); S=$(cd "$D/../../.." && pwd)
if [ $# -ge 1 ]; then W=$1; mkdir -p "$W"; else W=$(mktemp -d); trap 'rm -rf "$W"' EXIT; fi
# pc_key and the RAM row: the box PC file /data/apps/inkling2/pc/pc-msi-stealth16-a1vig.txt, lines 424 and 392.
printf 'pc_key msi-stealth16-a1vig\nmachine.memory.available_gb 57.71\n' > "$W/pc.txt"
python3 -I -B - "$S/tools/one/calib/kit" >> "$W/pc.txt" <<'PY'
import sys
sys.path.insert(0, sys.argv[1])
import one_calib
for r in one_calib.owner_rows():
    print("%s %s" % (r["key"], r["value"]))
PY
g++ -std=c++17 -Wall -Wextra -Werror -pthread -I "$S/engine/src" -I "$S/engine/src/one/core" "$D/ds4_pc_floor_test.cpp" -o "$W/ds4_pc_floor_test"
"$W/ds4_pc_floor_test" "$S/engine/data/one" "$W"
echo "PASS ds4_pc_floor"
