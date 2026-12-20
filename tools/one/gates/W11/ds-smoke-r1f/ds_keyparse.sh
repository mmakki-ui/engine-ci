#!/bin/bash
# ds_keyparse.sh LOG [A_JSON] - print "KEY VERDICT SOURCE" of the BISECT line of a ds_k17_key.sh log. ASD-STE100.
# The line can follow text with no newline (ds-w11-2.log: "keys {'u1': '1a5ee31BISECT N=key key=..."), so it is NOT searched at the line start: grep -o takes the BISECT text where it stands.
# Source: the BISECT line only. If the log has none, the key of A_JSON legs.u1.key (SOURCE a.json); else "none none none".
LOG=${1:?LOG}; AJ=${2:-}
b=$(grep -a -o 'BISECT N=[^ ]* key=[0-9a-f]* ref=[0-9a-f]* verdict=[A-Z]*' "$LOG" 2> /dev/null | tail -1)
if [ -n "$b" ]; then
  k=$(printf '%s' "$b" | sed -n 's/.* key=\([0-9a-f]*\) .*/\1/p'); v=$(printf '%s' "$b" | sed -n 's/.* verdict=\([A-Z]*\)$/\1/p')
  echo "${k:-none} ${v:-none} bisect-line"; exit 0
fi
if [ -n "$AJ" ] && [ -r "$AJ" ]; then
  k=$(python3 -I -c 'import json,sys; print((json.load(open(sys.argv[1]))["legs"]["u1"].get("key")) or "none")' "$AJ" 2> /dev/null)
  echo "${k:-none} none a.json"; exit 0
fi
echo "none none none"
