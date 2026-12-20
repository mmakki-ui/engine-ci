#!/usr/bin/env bash
# run_syntax.sh - U-B3b-4 desk check: g++ -fsyntax-only of the host side of the CUDA files against the real headers and a CUDA stub:
#   src/qwen4/qwen4_trunk.cu      (head_logits_init, qsa_layer_step, gdn_layer_step, trunk_state_alloc)
#   src/qwen4/qwen4_trunk_ops.cu  (fix turn 1: CudaTrunkOps and CudaMoeBackend, the card side of the hook bodies and of the expert movers)
#   src/qwen4/qwen4_mtp.cu        (U-B3b-5: the MTP buffers, the device KV of the slots, CudaMtpPrims)
#   src/qwen4/qwen4_kv_fmt.hpp    (U-B3b-5 fix turn 1: the table of the KV arrays of the formats 0 to 3; the calls of kv_append_q8_steps, kv_append_q4_steps and fwht256_cuda in qwen4_trunk_ops.cu are checked by the line above)
# It proves that the calls match the declared signatures. It does NOT prove nvcc compilation or the run on a card.
# (qwen4_hc.cu holds <<<>>> launches: the thread emulator compiles it, run_emu.sh.)
# Usage: bash tests/one/b3b4cuda/run_syntax.sh <engine folder>
set -euo pipefail
E=${1:?engine folder}
for f in qwen4_trunk.cu qwen4_trunk_ops.cu qwen4_mtp.cu; do
    g++ -std=c++17 -fsyntax-only -Wall -Wextra -Werror -x c++ -I "$E/src" -I "$E/include" -I "$E/tests/one/b3b4cuda/syntax" "$E/src/qwen4/$f"
    echo "run_syntax: $f OK (g++ -fsyntax-only)"
done
# U-B3b-5 fix turn 1: the host header of the KV format table stands alone (it is read by the card code and by the pool)
echo '#include "qwen4_kv_fmt.hpp"' | g++ -std=c++17 -fsyntax-only -Wall -Wextra -Werror -x c++ -I "$E/src/qwen4" -I "$E/src" -I "$E/include" -
echo "run_syntax: qwen4_kv_fmt.hpp OK (g++ -fsyntax-only)"
