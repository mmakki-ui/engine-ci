#!/bin/bash
# ONE-IMPL-R2.sh - unit tests for tools/one/clean_check.py one-impl and source-backed --na-list (PB:1304,1338). ASD-STE100.
set -u
D=$(cd "$(dirname "$0")" && pwd)
S=$(cd "$D/../../../.." && pwd)
CC="$S/tools/one/clean_check.py"
W=$(mktemp -d "${TMPDIR:-/tmp}/one_impl_r2.XXXXXX")
trap 'rm -rf "$W"' EXIT
mkdir -p "$W/engine/src/one/core" "$W/engine/src/inkling2" "$W/engine/src/dsv41" "$W/engine/src/qwen4"
cd "$W" || exit 2
fails=0
ck() { if [ "$2" = "$3" ]; then echo "ok   $1"; else echo "FAIL $1 (got $2 want $3)"; fails=$((fails+1)); fi; }

echo '#pragma once' > engine/src/one/core/one_a.hpp
echo '#pragma once' > engine/src/one/core/one_b.hpp
printf 'int ink_fn() {\n  return 1;\n}\n' > engine/src/inkling2/ink.cpp
printf 'int ds_fn() {\n  return 2;\n}\n' > engine/src/dsv41/ds.cpp
printf 'int q4_fn() {\n\n  return 3;\n}\n' > engine/src/qwen4/q4.cpp

cat > ink.d <<'EOF'
ink.o: engine/src/inkling2/ink.cpp engine/src/one/core/one_a.hpp engine/src/one/core/one_b.hpp
EOF
cat > ds.d <<'EOF'
ds.o: engine/src/dsv41/ds.cpp engine/src/one/core/one_a.hpp engine/src/one/core/one_b.hpp
EOF
cat > q4_full.d <<'EOF'
q4.o: engine/src/qwen4/q4.cpp engine/src/one/core/one_a.hpp engine/src/one/core/one_b.hpp
EOF
cat > q4_miss.d <<'EOF'
q4.o: engine/src/qwen4/q4.cpp engine/src/one/core/one_a.hpp
EOF

python3 -I -B "$CC" one-impl --root "$W" --deps ink.d --deps ds.d --deps q4_full.d >/dev/null
ck "all files present passes" $? 0

python3 -I -B "$CC" one-impl --root "$W" --deps ink.d --deps ds.d --deps q4_miss.d >/dev/null
ck "missing core header fails without --na-list" $? 1

printf 'qwen4|engine/src/one/core/one_b.hpp|no graph capture|engine/src/qwen4/q4.cpp:1\n' > na_ok.tsv
python3 -I -B "$CC" one-impl --root "$W" --deps ink.d --deps ds.d --deps q4_miss.d --na-list na_ok.tsv > out.txt
ck "source-backed --na-list passes" $? 0
grep -q "clean_check: NA (qwen4, engine/src/one/core/one_b.hpp):" out.txt
ck "NA row is printed explicitly" $? 0
grep -q "1 na rows used" out.txt
ck "NA count is reported in summary" $? 0

python3 -I -B "$CC" one-impl --root "$W" --deps ink.d --deps ds.d --deps q4_full.d --na-list na_ok.tsv > stale.txt
ck "stale --na-list row fails when header is already in .d" $? 1
grep -q "stale --na-list row" stale.txt
ck "stale --na-list message printed" $? 0

printf 'qwen4|engine/src/one/core/one_b.hpp|empty line|engine/src/qwen4/q4.cpp:2\n' > na_empty_ln.tsv
python3 -I -B "$CC" one-impl --root "$W" --deps ink.d --deps ds.d --deps q4_miss.d --na-list na_empty_ln.tsv >/dev/null
ck "empty source line fails" $? 1

printf 'qwen4|engine/src/one/core/one_b.hpp|missing file|engine/src/qwen4/nope.cpp:1\n' > na_miss_file.tsv
python3 -I -B "$CC" one-impl --root "$W" --deps ink.d --deps ds.d --deps q4_miss.d --na-list na_miss_file.tsv >/dev/null
ck "missing source file fails" $? 1

printf 'qwen4|engine/src/one/core/one_b.hpp|bad line|engine/src/qwen4/q4.cpp:99\n' > na_bad_ln.tsv
python3 -I -B "$CC" one-impl --root "$W" --deps ink.d --deps ds.d --deps q4_miss.d --na-list na_bad_ln.tsv >/dev/null
ck "out-of-range line fails" $? 1

printf 'bogus|engine/src/one/core/one_b.hpp|bad fam|engine/src/qwen4/q4.cpp:1\n' > na_bad_fam.tsv
python3 -I -B "$CC" one-impl --root "$W" --deps ink.d --deps ds.d --deps q4_miss.d --na-list na_bad_fam.tsv >/dev/null 2>&1
ck "unknown family exits 2" $? 2

echo "fails=$fails"
[ "$fails" = 0 ] && echo "PASS ONE-IMPL-R2"
exit "$fails"
