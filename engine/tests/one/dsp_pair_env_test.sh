#!/bin/bash
# DeepSeek pair lookup through the leg environment. Optional argument keeps the fixtures and resolver logs.
set -eu
D=$(cd "$(dirname "$0")" && pwd)
engine=$(cd "$D/../.." && pwd)
data=$engine/data/one
model=$data/gen/ds.model-facts.txt
if [ "$#" -gt 0 ]; then
    W=$1
    mkdir -p "$W"
else
    W=$(mktemp -d)
    trap 'rm -rf "$W"' EXIT
fi

g++ -std=c++17 -Wall -Wextra -Werror -pthread -I "$engine/src" -I "$engine/src/one/core" \
    "$D/dsp_pair_env_test.cpp" -o "$W/dsp_pair_env_test"

# Same PC fixture as dsp_lane_data_test.cpp. Only the pair row differs between the two auto legs.
printf 'gpu.alloc_gran_mib 8\n' > "$W/pc.txt"
cat > "$W/without.env" <<SET
STRATA_ONE_PROFILE=$data/one-profile.txt
STRATA_ONE_PC=$W/pc.txt
STRATA_ONE_MODEL=$model
STRATA_ONE_CLASS_MAX=B
SET
cat "$W/without.env" > "$W/with.env"
echo "STRATA_ONE_PAIR=$data/pair-msi-stealth16-a1vig-ds.txt" >> "$W/with.env"

run_leg() {
    env -i "$W/dsp_pair_env_test" "$W/$1.env" "$model" "$2" "$W/$1.table"
}

run_leg with 1
run_leg without -2

# With auto disabled the resolver can skip missing facts. The explicit decide_auto probe still has no verdict.
cat "$W/without.env" > "$W/control.env"
echo 'STRATA_ONE_LANE=0' >> "$W/control.env"
run_leg control -1
echo "PASS dsp_pair_env_test"
