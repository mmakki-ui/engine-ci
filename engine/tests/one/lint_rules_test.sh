#!/bin/bash
# lint_rules_test.sh - L1: the new lint-one rules fire on a bad file, the allow row works, a stale or bad row is caught. ASD-STE100.
D=$(cd "$(dirname "$0")" && pwd)
S=${S:-$(cd "$D/../../.." && pwd)}
CC="$S/tools/one/clean_check.py"
R="$S/tools/one/data/lint-one-rules.json"
W=$(mktemp -d "${TMPDIR:-/tmp}/l1_lint_test.XXXXXX")
trap 'rm -rf "$W"' EXIT
mkdir -p "$W/engine/src/one/core" "$W/engine/src/other"
cd "$W" || exit 2
fails=0
ck() { if [ "$2" = "$3" ]; then echo "ok   $1"; else echo "FAIL $1 (got $2 want $3)"; fails=$((fails+1)); fi; }

echo 'int a = 1;' > engine/src/one/core/ok.hpp
python3 -I "$CC" lint-one --root engine/src/one --rules "$R" >/dev/null; ck "clean tree exit" $? 0
echo '#define DS4_X 1' > engine/src/one/core/a.hpp
python3 -I "$CC" lint-one --root engine/src/one --rules "$R" | grep -q ":DS4_:"; ck "DS4_ rule" $? 0
echo 'int x = INK_Y;' > engine/src/one/core/a.hpp
python3 -I "$CC" lint-one --root engine/src/one --rules "$R" | grep -q ":INK_:"; ck "INK_ rule" $? 0
echo 'const char* s = "Deepseek";' > engine/src/one/core/a.hpp
python3 -I "$CC" lint-one --root engine/src/one --rules "$R" | grep -q ":deepseek:"; ck "deepseek rule (any case)" $? 0
echo '// DS4_ and INK_ and deepseek in a comment' > engine/src/one/core/a.hpp
python3 -I "$CC" lint-one --root engine/src/one --rules "$R" >/dev/null; ck "comment is not code" $? 0
echo 'int k_INK_Z = 1; int xDS4_Q = 2;' > engine/src/one/core/a.hpp
python3 -I "$CC" lint-one --root engine/src/one --rules "$R" >/dev/null; ck "INK_ after _ is no hit; xDS4_ no hit" $? 0
rm engine/src/one/core/a.hpp
echo 'const char* v = std::getenv( "STRATA_ONE_FOO");' > engine/src/other/b.cpp
python3 -I "$CC" lint-one --root engine/src/one --rules "$R" | grep -q ":getenv-STRATA_ONE:"; ck "raw getenv(STRATA_ONE_) outside one folder, root engine/src/one" $? 0
python3 -I "$CC" lint-one --root engine/src/one/core --rules "$R" | grep -q ":getenv-STRATA_ONE:"; ck "same, root engine/src/one/core" $? 0
echo 'const char* v = getenv(name);' > engine/src/other/b.cpp
python3 -I "$CC" lint-one --root engine/src/one --rules "$R" >/dev/null; ck "getenv with a variable name is no hit" $? 0
rm engine/src/other/b.cpp
# R1F: the old reader macro with a quoted STRATA_ONE_ name is a hit (it is std::getenv in the normal build)
echo 'const char* sw = STRATA_ONE_RD_OLD( "STRATA_ONE_SCHED");' > engine/src/one/core/c.hpp
python3 -I "$CC" lint-one --root engine/src/one --rules "$R" | grep -q ":RD_OLD-STRATA_ONE:"; ck "RD_OLD( STRATA_ONE_ name ) is a hit (root engine/src/one)" $? 0
python3 -I "$CC" lint-one --root engine/src/one/core --rules "$R" | grep -q ":RD_OLD-STRATA_ONE:"; ck "same, root engine/src/one/core" $? 0
echo 'const char* sw = STRATA_ONE_RD_ONE("STRATA_ONE_SCHED"); const char* o = STRATA_ONE_RD_OLD(name);' > engine/src/one/core/c.hpp
python3 -I "$CC" lint-one --root engine/src/one --rules "$R" >/dev/null; ck "RD_ONE and RD_OLD with a variable name are no hit" $? 0
rm engine/src/one/core/c.hpp

# the allow row: the file one_state.hpp with the line of the row
cat > engine/src/one/core/one_state.hpp <<'EOT'
static const char* const pre[] = { "INK_", "DS4_", "STRATA_ONE_" };
EOT
python3 -I "$CC" lint-one --root engine/src/one --rules "$R" >/dev/null; ck "allow row hides the line (root engine/src/one)" $? 0
python3 -I "$CC" lint-one --root engine/src/one/core --rules "$R" >/dev/null; ck "allow row hides the line (root engine/src/one/core)" $? 0
cat > engine/src/one/core/one_state.hpp <<'EOT'
static const char* const pre[] = { "INK_", "DS4_", "STRATA_ONE_", "X" };
EOT
python3 -I "$CC" lint-one --root engine/src/one --rules "$R" >/dev/null; ck "a changed line is a hit again (and the row is stale)" $? 1
python3 -I "$CC" lint-one --root engine/src/one --rules "$R" | grep -q "stale row"; ck "stale row is named" $? 0

# a row is stale only where its rule scope scanned the file (review 1 finding 3)
python3 -I "$CC" lint-one --root engine/src/one --rules "$R" --pattern-glob 'zzz*' | grep -q "stale row"; ck "pattern-glob that skips the row file: no stale row" $? 1
python3 -I "$CC" lint-one --root engine/src/one/core/ok.hpp --rules "$R" | grep -q "stale row"; ck "single-file root: no stale row" $? 1

# a bad allow row = usage fault exit 2
sed 's/"reason": "[^"]*"/"reason": ""/' "$R" > bad.json
python3 -I "$CC" lint-one --root engine/src/one --rules bad.json >/dev/null 2>&1; ck "allow row with no reason exits 2" $? 2

# P1 (U-ADAPT-LINT, ADAPT-AUDIT 3.2): the policy-literal rules. A number that sets a cap, a floor, a size or a time in decision code is a hit.
# A unit (1 << 20, 2 << 20, 1 << 30), a format, a hash, a file-header guard, a flag and a comment are not.
# pol FILE TEXT RULE WANT NAME: WANT 0 = the rule RULE fires on the file, WANT 1 = no policy rule fires (RULE "any").
rm -f engine/src/one/core/one_state.hpp bad.json   # the earlier cases leave a changed one_state.hpp: the tree must be clean here
pol() {
  mkdir -p "$(dirname "$1")"; printf '%s\n' "$2" > "$1"
  if [ "$3" = any ]; then python3 -I "$CC" lint-one --root engine/src/one --rules "$R" 2>&1 | grep -q ":policy-"
  else python3 -I "$CC" lint-one --root engine/src/one --rules "$R" 2>&1 | grep -q ":$3:"; fi
  ck "$5" $? "$4"; rm -f "$1"
}
python3 -I "$CC" lint-one --root engine/src/one --rules "$R" >/dev/null; ck "P1 clean tree exit (the real rules and allow rows, no file of the real tree)" $? 0
C=engine/src/one/core/p1.hpp
O=engine/src/one/opt/p1.hpp
# the bytes: a literal of 3 or more (2 for GiB) shifted by 20 or 30
pol $C 'size_t floor_bytes = 8ull << 30;' policy-byte-shift 0 "P1 byte-shift: 8ull << 30"
pol $C 'const long long r = 256LL << 20;' policy-byte-shift 0 "P1 byte-shift: 256LL << 20"
pol $O 'return n < (192ULL << 20);' policy-byte-shift 0 "P1 byte-shift: (192ULL << 20) in opt"
pol $C 'x = std::max<int64_t>(2LL << 30, y);' policy-byte-shift 0 "P1 byte-shift: 2LL << 30 (2 GiB)"
pol $C 'enum { A = 1 << 20, B = 2 << 20, G = 1 << 30 }; const unsigned long long u = 1ull << 30, h = 2ull << 20;' any 1 "P1 byte-shift: 1 << 20, 2 << 20, 1 << 30 are units"
pol $C 'if (hdr[2] > (64u << 20)) return -1;' any 1 "P1 byte-shift: a file-header guard is a format"
pol $C 'h ^= 0x9E3779B97F4A7C15ULL; h *= 1099511628211ULL; k = (h << 20) | (h >> 30);' any 1 "P1 a hash magic and a shift of a variable are no hit"
pol $C '// vram_mib >= 12000 and 8ull << 30 and kMaxJobs = 128 and gfx12 in a comment' any 1 "P1 a test value in a comment is no hit"
# the cap macros
pol $C '#define ONE_HUGE_CAP_BYTES 8000000000LL' policy-cap-macro 0 "P1 cap-macro: ONE_HUGE_CAP_BYTES 8000000000LL"
pol $C '#define ONE_ROUTE_MAX_EXPERTS 256' policy-cap-macro 0 "P1 cap-macro: ONE_ROUTE_MAX_EXPERTS 256"
pol $O '#define STRATA_TC_AUTO_US 46' policy-cap-macro 0 "P1 cap-macro: STRATA_TC_AUTO_US 46 (opt)"
pol $C '#define STRATA_TC_MIN_SHARE 0.5' policy-cap-macro 0 "P1 cap-macro: a float value"
pol $C '#define ONE_HUGE_HAS_STATE 1
#define ONE_CACHE_LRU 1
#define ONE_POOL_SLOTS_PARENT 1
#define STRATA_RD_MAX_DIM 4
#define STRATA_AS_NONE 0' any 1 "P1 cap-macro: a flag, a mode id and a format size are no hit"
# the constants
pol $C 'constexpr int kMaxJobs = 128;' policy-constexpr-cap 0 "P1 constexpr-cap: kMaxJobs = 128"
pol $O 'static constexpr float kDecayPerToken = 0.97857206f;' policy-constexpr-cap 0 "P1 constexpr-cap: a float constant"
pol $C 'inline constexpr int kAutoSlots = 128;' policy-constexpr-cap 0 "P1 constexpr-cap: kAutoSlots (inline)"
pol $C 'static const int kMax = 4;' policy-constexpr-cap 0 "P1 constexpr-cap: static const kMax"
pol $C 'constexpr int64_t kAllocGran = 2LL << 20; constexpr int kBodyAlign = 4096; constexpr int kHalves = 2; static constexpr int kRoundMin = 2;' any 1 "P1 constexpr-cap: an alignment, a count of 2 and a Min of 2 are no hit"
# the defaults of a member, an argument or a field
pol $C 'uint64_t low_mib = 192, target_mib = 352;' policy-member-default 0 "P1 member-default: low_mib = 192"
pol $C 'explicit Pool(int n, int spin_us = 200) {}' policy-member-default 0 "P1 member-default: an argument spin_us = 200"
pol $C 'int threads = 8;' policy-member-default 0 "P1 member-default: threads = 8"
pol $O 'h->decay = 0.75;' policy-member-default 0 "P1 member-default: h->decay = 0.75"
pol $C 'int min_tokens = 1; int slots = 0; uint64_t budget_bytes = 0; double prompt_ms = 0.0; int threads = 0;' any 1 "P1 member-default: 0 and 1 are no hit"
# the clamp of a fact with two literals
pol $C 'inline int default_threads(int n) { return std::min(16, std::max(2, n / 2)); }' policy-clamp-literal 0 "P1 clamp-literal: min(16, max(2, n / 2))"
pol $C 'static const int split = std::max(1, std::min(16, std::atoi(v)));' policy-clamp-literal 0 "P1 clamp-literal: max(1, min(16, atoi(v)))"
pol $C 'int q = std::max(-127, std::min(127, (int) std::lrintf(x * inv))); int j = std::min(n, 16); int k = std::max(1, n);' any 1 "P1 clamp-literal: a quantizer clamp and one literal are no hit"
pol $C 'cum *= std::max(0.0f, std::min(1.0f, conf)); int z = std::max(0, std::min(1, n));' any 1 "P1 clamp-literal: a clamp to 0 .. 1 is no hit"
# the branch on a fact of the PC or of the model
pol $C 'long long rm = vram_mib >= 12000.0 ? 200LL : 128LL;' policy-vram-ram-branch 0 "P1 vram-ram-branch: vram_mib >= 12000"
pol $O 'if (n_experts > 128 || n > kMaxPairs) return -1;' policy-vram-ram-branch 0 "P1 vram-ram-branch: n_experts > 128"
pol $C 'if (ram_avail < 16000) x = 1;' policy-vram-ram-branch 0 "P1 vram-ram-branch: ram_avail < 16000"
pol $C 'if (vram_mib >= min_mib && n_experts > top_k && ram_avail < need) x = 1; if (n_layers == 0) y = 2;' any 1 "P1 vram-ram-branch: a compare with a variable is no hit"
# the store cap
pol $C 'const double cap = one_store_cap_gb(a, b, 0.0, 12.0, 4.0, 0.0);' policy-store-cap-lit 0 "P1 store-cap-lit: 12.0, 4.0"
pol $C 'const double cap = one_store_cap_gb(a, b, 0.0, floor_gb, min_gb, 0.0);' any 1 "P1 store-cap-lit: names and 0.0 are no hit"
# the name of a GPU in decision code (rule scope src, the folders of the engine: one, dsv41, inkling2, qwen4)
pol engine/src/dsv41/p1.hpp 'return !v026 && gfx12 ? 0.5f : 0.0f;' policy-hw-arch-name 0 "P1 hw-arch-name: gfx12 in dsv41"
pol engine/src/dsv41/p1.hpp 'constexpr uint64_t kFasterModeVramMax = 16ull << 30;' policy-hw-arch-name 0 "P1 hw-arch-name: kFasterModeVramMax in dsv41"
pol engine/src/dsv41/p1.cu 'ok = std::strncmp(prop.gcnArchName, "gfx1151", 7) == 0;' policy-hw-arch-name 0 "P1 hw-arch-name: a gfx string compare"
pol engine/src/inkling2/p1.cu '} else if (sm_cc >= 89 && opts.max_ctx > 16384) {' policy-hw-arch-name 0 "P1 hw-arch-name: sm_cc >= 89 in inkling2"
pol engine/src/qwen4/p1.hpp 'if (std::strstr(name, "RTX 4090") != nullptr) x = 1;' policy-hw-arch-name 0 "P1 hw-arch-name: a product name in strstr"
pol engine/src/one/core/p1.hpp 'if (arch == "gfx1201") x = 1;' policy-hw-arch-name 0 "P1 hw-arch-name: gfx1201 in one/core"
pol engine/src/dsv41/p1.cu 'if (sm_cc >= 80 && sm_cc < 89) tc = 1; std::printf("a 7-GPU RTX 3090 rig, 8K prompt\n");' any 1 "P1 hw-arch-name: a capability gate and a text of a message are no hit"
pol engine/src/core/p1.cpp 'if (gfx_arch_is(gcn_arch, "gfx1151")) return true;' any 1 "P1 hw-arch-name: the old engine folders are outside the rule (only)"
# a root that is the core folder reaches the rules too
mkdir -p engine/src/one/core; echo 'constexpr int kMaxJobs = 128;' > engine/src/one/core/p1.hpp
python3 -I "$CC" lint-one --root engine/src/one/core --rules "$R" 2>&1 | grep -q ":policy-constexpr-cap:"; ck "P1 root engine/src/one/core reaches the policy rules" $? 0
rm -f engine/src/one/core/p1.hpp
# the allow row of a policy rule: it hides the line; a changed line is a hit again and the row is stale; the row of a rule with 2 ids works
python3 -I - "$R" > allow2.json <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
d["allow"].append({"file": "core/p1.hpp", "rule": ["policy-byte-shift", "policy-member-default"], "line": "size_t floor_bytes = 8ull << 30;", "reason": "owed: U-ADAPT-CORE (ADAPT-AUDIT)"})
print(json.dumps(d))
PY
echo 'size_t floor_bytes = 8ull << 30;' > engine/src/one/core/p1.hpp
python3 -I "$CC" lint-one --root engine/src/one --rules allow2.json >/dev/null; ck "P1 allow row hides a policy hit (2 rule ids in one row)" $? 0
echo 'size_t floor_bytes = 9ull << 30;' > engine/src/one/core/p1.hpp
python3 -I "$CC" lint-one --root engine/src/one --rules allow2.json | grep -q "stale row"; ck "P1 a changed policy line: the row is stale" $? 0
python3 -I "$CC" lint-one --root engine/src/one --rules allow2.json | grep -q ":policy-byte-shift:"; ck "P1 a changed policy line: the new literal is a hit" $? 0
rm -f engine/src/one/core/p1.hpp

echo "fails=$fails"
[ "$fails" = 0 ] && echo "LINT RULES TEST: ALL PASS"
exit "$fails"
