#!/bin/bash
# REUSE-PARITY.sh - One host replay test for conversation-state reuse across all 3 port forms (Ruling AL.3, SPEED-GATE-KEEP-RULING.md section 2 part 1). ASD-STE100.
# Runs the real core (Keep, Slots, Commands, Step, ParkStore, SessionMem) with a counting model behind each port form and checks per-request counts against stored records:
#   1. tag-image   (reuse_parity_data/form_tag_image.tsv,   reuse_parity_data/counts_tag_image.tsv,   pair-msi-stealth16-a1vig-ds.txt)
#   2. whole-image (reuse_parity_data/form_whole_image.tsv, reuse_parity_data/counts_whole_image.tsv, pair-msi-stealth16-a1vig-ink.txt)
#   3. paged-table (reuse_parity_data/form_paged_table.tsv, reuse_parity_data/counts_paged_table.tsv, pair-msi-stealth16-a1vig-q4.txt)
set -e
D=$(cd "$(dirname "$0")" && pwd)
S=$(cd "$D/../../.." && pwd)
O=${TMPDIR:-$HOME}/reuse_parity.$$
mkdir -p "$O"; trap 'rm -rf "$O"' EXIT
INC="-I $S/src/one/core -I $S/src/one/opt -I $S/src -I $S/include"
nice -n 19 g++ -std=c++17 -O1 -Wall -Wextra -Werror -pthread $INC "$D/reuse_parity.cpp" -o "$O/reuse_parity"
"$O/reuse_parity" \
    "$D/reuse_parity_data/form_tag_image.tsv"   "$S/data/one/pair-msi-stealth16-a1vig-ds.txt" \
    "$D/reuse_parity_data/form_whole_image.tsv" "$S/data/one/pair-msi-stealth16-a1vig-ink.txt" \
    "$D/reuse_parity_data/form_paged_table.tsv" "$S/data/one/pair-msi-stealth16-a1vig-q4.txt"
