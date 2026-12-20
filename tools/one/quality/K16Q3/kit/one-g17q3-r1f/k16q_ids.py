#!/usr/bin/env python3
"""k16q_ids.py SRC.json N OUT.txt - write the first N token ids of a replay request file (key "ids") as one comma list. ASD-STE100.
Used by the quality arms of the K16 kit (mode k16q): --dump-ref and --kld-eval take the same list (--prompt-ids). Exit 2: a bad file or fewer than N ids (no guess, no padding).
Prints one line: ids N SHA16 (the sha256 of the list text, first 16 hex)."""
import hashlib, json, sys
if len(sys.argv) != 4:
    sys.exit("usage: k16q_ids.py SRC.json N OUT.txt")
src, n, out = sys.argv[1], sys.argv[2], sys.argv[3]
try:
    n = int(n)
    ids = json.load(open(src))["ids"]
except (OSError, ValueError, KeyError, TypeError) as e:
    print("k16q_ids.py: bad input %s: %s" % (src, e)); sys.exit(2)
if n < 2 or len(ids) < n or not all(isinstance(x, int) for x in ids[:n]):
    print("k16q_ids.py: %s has %d ids; N %d is not possible" % (src, len(ids), n)); sys.exit(2)
t = ",".join(str(x) for x in ids[:n])
open(out, "w", newline="\n").write(t)
print("ids %d %s" % (n, hashlib.sha256(t.encode()).hexdigest()[:16]))
