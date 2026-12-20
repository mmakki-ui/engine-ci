#!/bin/bash
# Independent host regressions. Keep paths qualified (e2 and e5 both have DRAFT).
# Requires g++ with C++20, ASan/UBSan and AVX2/FMA/F16C support, nm and Python 3.
set -eu
D=$(cd "$(dirname "$0")" && pwd)
O=${1:?expected host test scratch directory}
cuda=${CUDA_INC:-/usr/local/cuda-13.0/include}
units=(
    e2/DRAFT e2/HSDS-FIX e2/HSINK-FIX e2/HSQ4-FIX e2/SWAP-DRAFTER-CORE e2/SWAP-Q4
    e3/DSPARK-GRAPH
    e4/Q-DRAFT-ROWS e4/Q4-HYGIENE e4/Q4-YARN
    e5/DS-ZC-WORD e5/DSPARK-KIND-FACTS e5/DSPARK-RES-FIX e5/G2-HOOKS-FIX
    e5/G4A-E1E2 e5/KEEP-MARKS-E2 e5/ONE-IMPL-R2 e5/START-Q4 e5/STORE-TRACE
)
for unit in "${units[@]}"; do
    script="$D/$unit.sh"
    [[ -f $script ]] || { echo "Missing host unit $script" >&2; exit 1; }
    expected="PASS ${unit#*/}"
    args=()
    case $unit in
        e2/HSQ4-FIX) expected="PASS HSQ4-FIX (4 cases)" ;;
        e2/HSDS-FIX)
            if [[ ! -f $cuda/cuda_runtime_api.h ]]; then
                echo "SKIP $unit (missing $cuda/cuda_runtime_api.h)"
                continue
            fi ;;
        e3/DSPARK-GRAPH)
            if [[ ! -f $cuda/cuda_runtime.h ]]; then
                echo "SKIP $unit case B (missing $cuda/cuda_runtime.h)"
                args=(A C)
            fi ;;
    esac
    log="$O/${unit/\//_}.txt"
    START_Q4_OK_DIR="$O" bash "$script" "${args[@]}" >"$log" 2>&1 || {
        rc=$?
        cat "$log" >&2
        echo "$unit failed (rc=$rc)" >&2
        exit "$rc"
    }
    last=$(tail -n 1 "$log")
    if [[ $last != "$expected" ]]; then
        cat "$log" >&2
        echo "$unit expected final line '$expected'" >&2
        exit 1
    fi
    echo "$last"
done
