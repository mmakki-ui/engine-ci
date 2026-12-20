#!/usr/bin/env bash
# run_emu.sh - U-B3b-3 desk test of the run-time PLE postops kernels (no CUDA, no box).
# Usage: bash tests/one/b3b3cuda/run_emu.sh <engine folder> <old native_ple_postops.cu> [work folder]
# <old native_ple_postops.cu> = the frozen text of the file before the unit (the backup in D/qwen4/backups-b3b/U-B3b-3/), for the bit-for-bit check against the old kernels.
set -euo pipefail
E=${1:?engine folder}; OLD=${2:?old native_ple_postops.cu}; W=${3:-$HOME/w_tmp/b3b3/emu}
mkdir -p "$W"; S="$E/tests/one/b3b3cuda"
FL="-std=c++20 -O1 -ffp-contract=off -Wall -Wno-unknown-pragmas -Wno-unused-variable -Wno-restrict -pthread -I $S -I $E/include -I $E/src"
python3 -I -B "$S/shim_launch.py" "$E/src/kernels/cuda/native_gr_norm.cu" "$W/gr_norm.cpp"
python3 -I -B "$S/shim_launch.py" "$E/src/kernels/cuda/native_ple_postops.cu" "$W/new_postops.cpp"
python3 -I -B "$S/shim_launch.py" "$OLD" "$W/old_postops.cpp" --ns-old
for f in gr_norm new_postops old_postops; do g++ $FL -c "$W/$f.cpp" -o "$W/$f.o" & done; wait
g++ $FL "$S/qwen4_ple_postops_emu_test.cpp" "$W/gr_norm.o" "$W/new_postops.o" "$W/old_postops.o" -o "$W/ple_postops_emu"
"$W/ple_postops_emu"
