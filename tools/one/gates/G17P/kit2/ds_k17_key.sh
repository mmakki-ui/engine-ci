#!/bin/bash
# ds_k17_key.sh NAME N PKG - K17 copy of ds_key_leg.sh (box, sha a9ee2447...; ref/ds_key_leg.sh). ASD-STE100. NOT RUN. Change: the switches of the leg are the WHOLE set of the build under test (env KEYSW, required), not the v9 REFCANON; the box script is not changed.
# It runs ONE leg of the package dsv41-bisect-N with the switches of the whole set of the build under test (env KEYSW, set as REFCANON at line 17; the v9 REFCANON of ds_one_job.sh:47 is not used) and the instruments (INSTR, :63), through t1_legs.py
# (build-work/t1_legs.py, sha16 2e94cb58bae87d10), which runs dsv41_v48_longid2.py run_leg: 3 long prompts + 3 short prompts, temperature 0, 64 tokens each, a new slot folder.
# The key is g.key(o) of the answers of the 3 long prompts (dsv41_v48_longid2.py:104). Any changed greedy token changes the key.
# Output: one line "BISECT N=<n> key=<key> ref=1a5ee31d7e64f73f verdict=SAME|DIFFER placement=<hash> ok=<True|False>" and a row in $RES/bisect-results.tsv (N, key, verdict).
# Records of the time: a leg took 100 s (exec/ident-ds-1720/a.log:3-4, 14:34:06 to 14:35:46); a gate with 7 legs 1.7 min each.
# PRECONDITION (Mo rule, BUILDER-UPDATES.md 4): the box is free. This job refuses when a DS4_* or STRATA_* variable is set, TIMED exists, or the 1-minute load is 1.0 or more.
# rc: 0 the leg ran and the verdict is printed; 1 a check failed; 2 the leg did not run as asked; 100 TIMED exists.
DRY=${INK_DRY:-0}
set -u
NAME=${1:?NAME}; N=${2:?N}
BW=${BW:-/data/apps/build-dsv41/build-work}; RES=${DS_RES:-/data/apps/build-dsv41/bench-cpulane/results}
LEGS=${LEGS:-$BW/t1_legs.py}; SHA_LEGS=${SHA_LEGS_PIN:-2e94cb58bae87d10}   # (desk test hook SHA_LEGS_PIN)
PY=${JL_PYTHON:-python3}
REFKEY=1a5ee31d7e64f73f; REFPLACE=bb95df2d763dec92
KEYSW=${KEYSW:?KEYSW: the DS4_* and STRATA_* switches of the set under test (comma list)}; REFCANON="$KEYSW"   # K17: the set of the build, no v9 copy
INSTR="DS4_PLACE_HASH=1,DS4_TRACE={p}.route.bin,DS4_CTXDRAFT_LOG={p}.steps.csv,DS4_PROF=1"   # DS4_STORE_GB=55 is in REFCANON
OUT=$RES/bisect-$NAME; PKG=${3:-dsv41-bisect-$N}
LEGSPEC="u1=$PKG,$REFCANON,$INSTR"
REFLEG=""; [ "${WITH_REF:-0}" = 1 ] && REFLEG="ref=lanev50,$REFCANON,$INSTR"   # WITH_REF=1: a second leg of the reference package (+1.7 min); the key of record is the same in three gates
ts() { printf '%(%T)T' -1; }
fail() { echo "$(ts) FAIL: $*"; exit 1; }
echo "$(ts) job-leg-bisect.sh $NAME N=$N package=$PKG dry=$DRY"
if [ "$DRY" = 1 ]; then
  echo "DRY  step 1: refuse when DS4_*/STRATA_* is in the environment, TIMED exists, or the load is 1.0 or more; $LEGS sha16 $SHA_LEGS"
  echo "DRY  step 2: $PY -I -B $LEGS --out $OUT/a $LEGSPEC $REFLEG"
  echo "DRY  step 3: read $OUT/a.json: legs.u1.key against $REFKEY; print the line BISECT ...; add N, key, verdict to $RES/bisect-results.tsv"
  echo "DRY  end: nothing ran"; exit 0
fi
if env | grep -q -E '^(DS4_|STRATA_)'; then fail "a DS4_* or STRATA_* variable is set in the environment"; fi
# 18:4x fix: the queue makes TIMED for each card job itself, so a TIMED test here refuses every run; the queue serializes the card.
for i in $(seq 1 24); do read -r l1 _ < "${LOADAVG_FILE:-/proc/loadavg}"; awk -v l="$l1" 'BEGIN{exit !(l<1.0)}' && break; sleep 10; done; awk -v l="$l1" 'BEGIN{exit !(l<1.0)}' || fail "the box is loaded (load1 $l1 after 240 s)"
[ "$(sha256sum < "$LEGS" | cut -c1-16)" = "$SHA_LEGS" ] || fail "$LEGS is not pinned $SHA_LEGS"
D=${ENGINE_DIR:-$HOME/.local/share/strata/install/engine-dsv41}; P=$D/0.1.59-linux-x86_64-cuda-cuda13-$PKG
[ -x "$P/strata-dsv41" ] || fail "no package $P"
[ -n "${3:-}" ] || grep -q "\"n\":$N," "$P/BUILD.json" || fail "$P/BUILD.json does not name n=$N"
mkdir -p "$OUT"
nice -n 19 "$PY" -I -B "$LEGS" --out "$OUT/a" $LEGSPEC $REFLEG > "$OUT/legs.out" 2>&1; rc=$?
tail -2 "$OUT/legs.out"
[ -f "$OUT/a.json" ] || fail "no $OUT/a.json (rc $rc)"
"$PY" -I -B - "$OUT/a.json" "$N" "$REFKEY" "$REFPLACE" "$RES/bisect-results.tsv" <<'PYEOF'
import json, sys
j = json.load(open(sys.argv[1])); n = sys.argv[2]; ref = sys.argv[3]; rp = sys.argv[4]
u = j["legs"]["u1"]; key = u.get("key"); ok = bool(u.get("ok")); pl = (u.get("lines") or {}).get("placement_hash") or []
verdict = "SAME" if ok and key == ref else "DIFFER"
print("BISECT N=%s key=%s ref=%s verdict=%s placement=%s (ref placement %s) ok=%s" % (n, key, ref, verdict, ",".join(pl), rp, ok))
open(sys.argv[5], "a").write("%s\t%s\t%s\n" % (n, key, verdict))
sys.exit(0 if ok else 2)
PYEOF
exit $?
