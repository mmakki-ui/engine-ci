#!/usr/bin/env bash
# Compile and link only. Do not execute any linked target.
set -euo pipefail
case "$1" in
  ink) target=strata-inkling; sub=inkling2; flags=(-U INK_ONE_BIN) ;;
  ds) target=strata-dsv41; sub=dsv41; flags=(-U DS4_ONE_BIN -DSTRATA_BUILD_DSV41=ON -DSTRATA_GGML_BASE_NATIVE=ON) ;;
  q4) target=strata-qwen4; sub=qwen4
      sources=$(printf '%s\n' "$PWD"/engine/src/qwen4/*.cu | paste -sd ';' -)
      flags=(-DSTRATA_BUILD_QWEN4=ON -DSTRATA_QWEN4_MAIN=ON -DSTRATA_GEOMETRY=q4_lite "-DSTRATA_QWEN4_CARD_SOURCES=$sources") ;;
  *) exit 2 ;;
esac
b="$O/build"
cuda=/usr/local/cuda-13.0
export PATH="$cuda/bin:$PATH"
df -h "$O"
cmake -G 'Unix Makefiles' -S engine -B "$b" "${flags[@]}" \
  -DSTRATA_ENABLE_CUDA=ON -DCMAKE_CUDA_COMPILER="$cuda/bin/nvcc" \
  -DCMAKE_CUDA_ARCHITECTURES=89 -DSTRATA_BUILD_TESTS=OFF \
  -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON '-DCMAKE_INSTALL_RPATH=$ORIGIN' \
  -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
grep -Fq 'one_main.cpp.o' "$b/src/$sub/CMakeFiles/$target.dir/link.txt"
if grep -Eq '^(INK|DS4|Q4|QWEN4)_ONE_BIN:' "$b/CMakeCache.txt";then exit 1;fi
python3 -I -B tools/one/clean_check.py lint-one --root engine/src/one
echo "${BUILD_WIDTH:?}" > "$O/width"
/usr/bin/time -v cmake --build "$b" --target "$target" --parallel "$BUILD_WIDTH"
bin="$b/src/$sub/$target"
test -s "$bin" && test -x "$bin"
grep -aqF 'usage: strata-one --model' "$bin"
grep -aqF 'STRATA_ONE_PROFILE, STRATA_ONE_PC and STRATA_ONE_PAIR must name the data files of the one core' "$bin"
out="${RUNNER_TEMP:?}/linked"
mkdir -p "$out"
cp "$bin" "$out/"
(cd "$out" && sha256sum "$target" > SHA256SUMS && stat -c '%n %s' "$target")
