#!/bin/bash
# INK-IDLE-KEEP.sh - host test for review rank 17 item 3 (18 Dec 2026). ASD-STE100.
# The idle promote of the expert pool must keep the room of the next admit free, from the data row pair.pool.idle_keep_mib.
# Not there = 0 = the old binary (promote to the reserve row only).
# Needs g++ and python3 only. INK_MAIN=<file> tests another copy of one_main.cpp (the test must FAIL on the file of the base commit).
# Prints PASS INK-IDLE-KEEP and exits 0.
set -u
D=$(cd "$(dirname "$0")" && pwd)
E=$(cd "$D/../../.." && pwd)
MAIN="${INK_MAIN:-$E/src/one/one_main.cpp}"
SCRATCH="${INK_RES_TMP:-$HOME}"
case "$SCRATCH" in /tmp|/tmp/*) echo "FAIL INK-IDLE-KEEP: INK_RES_TMP must not be under /tmp"; exit 2 ;; esac
T=$(mktemp -d "$SCRATCH/.ink-idle-keep.XXXXXX")
trap 'rm -rf "$T"' EXIT
fail() { echo "FAIL INK-IDLE-KEEP: $*"; exit 1; }
[ -f "$MAIN" ] || fail "missing $MAIN"

grep -q '"pair.pool.idle_keep_mib", 0, 1e9, false' "$MAIN" || fail "the row pair.pool.idle_keep_mib is not in kRows (optional, 0 .. 1e9)"
grep -q 'R_POOL_IDLE_KEEP_MIB' "$MAIN" || fail "no enum entry R_POOL_IDLE_KEEP_MIB"
# the enum order and the kRows order must agree: the row stands right after pair.pool.slots_max
python3 -I -B - "$MAIN" "$T/fn.inc" <<'PY' || fail "the idle hook does not use idle_keep_bytes, or the order of the rows is wrong"
import re, sys
s = open(sys.argv[1], encoding="utf-8").read()
i = s.index("serve.hooks.idle")
j = s.index("serve.hooks.at_end", i)
hook = s[i:j]
assert "idle_keep_bytes(" in hook and "R_POOL_IDLE_KEEP_MIB" in hook, "hook"
assert re.search(r"R_POOL_SLOTS_MAX,\s*R_POOL_IDLE_KEEP_MIB", s), "enum order"
assert re.search(r'"pair\.pool\.slots_max".*\n\s*\{"pair\.pool\.idle_keep_mib"', s), "row order"
k = s.index("uint64_t idle_keep_bytes(")
depth = 0; started = False; out = []
for ch in s[k:]:
    out.append(ch)
    if ch == "{": depth += 1; started = True
    elif ch == "}":
        depth -= 1
        if started and depth == 0: break
open(sys.argv[2], "w").write("".join(out) + "\n")
PY
cat > "$T/t.cpp" <<'EOF'
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include "fn.inc"
static int g_fails = 0;
#define CHECK(c, ...) do { if (!(c)) { ++g_fails; std::printf("FAIL line %d: ", __LINE__); std::printf(__VA_ARGS__); std::printf("\n"); } else { std::printf("ok   "); std::printf(__VA_ARGS__); std::printf("\n"); } } while (0)
int main() {
    CHECK(idle_keep_bytes(304.0 * 1048576.0, 0.0) == (uint64_t) (304ull << 20), "row absent (0): the reserve only (old binary)");
    CHECK(idle_keep_bytes(304.0 * 1048576.0, 512.0) == (uint64_t) ((304ull + 512ull) << 20), "row 512: reserve + 512 MiB");
    CHECK(idle_keep_bytes(-5.0, 100.0) == (uint64_t) (100ull << 20), "a negative reserve counts 0");
    CHECK(idle_keep_bytes(0.0, -7.0) == 0ull, "a negative row counts 0");
    std::printf("SUMMARY: %d fail(s)\n", g_fails);
    return g_fails ? 1 : 0;
}
EOF
nice -n 19 g++ -std=c++17 -Wall -Wextra -Werror -I"$T" "$T/t.cpp" -o "$T/t" || fail "compile failed"
"$T/t" || fail "host test failed"
echo "PASS INK-IDLE-KEEP"
