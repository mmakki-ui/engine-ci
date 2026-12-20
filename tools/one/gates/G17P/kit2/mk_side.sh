#!/bin/bash
# mk_side.sh SETFILE main|two - print the side of one load: every DS4_* and STRATA_* line of the set file (comma list), the MULTI_SESSION items on the two load, and REPLAY_PROF=off. ASD-STE100.
F=${1:?set file}; M=${2:?main or two}
S=$(grep -E "^(DS4|STRATA)_[A-Z0-9_]+=" "$F" | tr -d ' \r' | paste -sd, -)
if [ "$M" = two ]; then X=$(sed -n 's/^MULTI_SESSION=//p' "$F" | tr -d ' \r' | head -1); [ -n "$X" ] && S="$S,$X"; fi
echo "$S,REPLAY_PROF=off"
