#!/usr/bin/env bash
# run_emu.sh - U-B3b-4 desk test of the REAL kernels of qwen4_hc.cu and of the GDN conv kernel of verify_kernels.cu (no CUDA, no nvcc, no box).
# Usage: bash tests/one/b3b4cuda/run_emu.sh <engine folder> [work folder]
# The thread emulator is the one of U-B3b-3 (tests/one/b3b3cuda). It does not prove nvcc code generation (fast-math, FMA contraction): the card check stays.
set -euo pipefail
E=${1:?engine folder}; W=${2:-$HOME/w_tmp/b3b4/emu}
mkdir -p "$W"; S="$E/tests/one/b3b4cuda"; S3="$E/tests/one/b3b3cuda"
FL="-std=c++20 -O1 -ffp-contract=off -Wall -Wno-unknown-pragmas -Wno-unused-variable -Wno-restrict -pthread -I $S -I $S3 -I $E/include -I $E/src"
python3 -I -B "$S3/shim_launch.py" "$E/src/qwen4/qwen4_hc.cu" "$W/qwen4_hc.cpp"
python3 -I -B "$S/shim_extract.py" "$E/src/kernels/cuda/verify_kernels.cu" "$W/gdn_conv_kernel.inc"
g++ $FL -c "$W/qwen4_hc.cpp" -o "$W/qwen4_hc.o"
g++ $FL -I "$W" "$S/qwen4_hc_gdn_emu_test.cpp" "$W/qwen4_hc.o" -o "$W/hc_gdn_emu"
"$W/hc_gdn_emu"
