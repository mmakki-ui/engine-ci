#!/bin/bash
# Device front end only. Match the N01/N02 translation units and check header coverage.
set -eu
cuda=/usr/local/cuda-13.0
flags=(-std=c++20 --generate-code=arch=compute_89,code=compute_89 -DNDEBUG -DSTRATA_CUBLASLT_MXFP8=1 -DSTRATA_Q6K_EXPERTS=1 -DSTRATA_VERIFY_MAX_T=8 '-DSTRATA_VERSION="0.1.66"' -Iengine/include -isystem "$cuda/include/cccl")
case "$1" in
  ink) tu=inkling2/cuda/ink_cuda_backend.cu
       header=inkling2/cuda/ink_kv_ops.cuh
       flags+=(-Iengine/src/inkling2/cuda -Iengine/src/inkling2 -Iengine/src/hy4flash/run -Iengine/third_party/stb -Iengine/third_party/zstd-dec --expt-relaxed-constexpr -Xcompiler=-fPIC,-msse4.2,-mno-avx,-mno-avx2,-mno-fma,-mno-f16c) ;;
  ds) tu=dsv41/ds4_model.cu
      header=one/opt/one_stage_pick.cuh
      flags+=('-DDS4_BUILD_ID="one-p1"' -DSTRATA_DSV41_TQ_CPU=1 -DSTRATA_HAVE_DFLASH2=1 -DSTRATA_NATIVE_EXPERTS=1 -DSTRATA_OWN_CPU_QUANT=1 -DSTRATA_PREFILL_FUSED=1 -DSTRATA_PREFILL_MMQ=1 -Iengine/src/dsv41/compat -Iengine/src/dsv41 -Iengine/third_party/ggml -Iengine/src/prefill -Iengine/third_party/strata-ggml/ggml/include) ;;
  q4) tu=qwen4/qwen4_family_step.cu
      header=qwen4/qwen4_one_hub.hpp
      mkdir -p "$O/geo/strata/core"
      echo '#include "strata/core/geometries/q4_lite.hpp"' > "$O/geo/strata/core/geometry_selected.hpp"
      flags+=(-I"$O/geo" -Iengine/src/one -Iengine/src -DSTRATA_HAVE_DFLASH2=1 -DSTRATA_NATIVE_EXPERTS=1 -DSTRATA_OWN_CPU_QUANT=1) ;;
  *) exit 2 ;;
esac
"$cuda/bin/nvcc" "${flags[@]}" -cuda -Xcicc -O0 -MD -MF "$O/deps" -o "$O/out.cpp.ii" "engine/src/$tu"
test -s "$O/out.cpp.ii"
grep -Fq "/${header##*/}" "$O/deps"
