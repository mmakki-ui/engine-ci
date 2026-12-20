#!/bin/bash
# chk_kg3_r1f.sh NAME TAGX PKG SWITCHES (G17P fix try 1: a copy of exec/fc-fusions/job-leg-chk.sh under a NEW name; the exec copy is not changed. New: (1) it REFUSES a result folder $OUT that already holds files, exit 3 (BLOCKER 1: the 30 Nov folder chk-dsv41-chk-kg3 would add old lines to the grep -r counts); (2) in a real run it checks sha256sum -c DATA.sha256 in the package folder, exit 3 (MINOR 5; FABLE-RULING-REGR-5DEC.md section 11 item 6)). Text of the old file: job-leg-chk.sh NAME TAGX PKG SWITCHES - BOX card job (one engine leg, about 2 min), form of job-leg-key.sh (exec/ident-ds-bisect/fallback; leg "u1" of ds_one_job.sh). ASD-STE100. Desk form 30 Nov 2026. NOT RUN.
# It runs ONE leg of the package PKG (dsv41-bisect-fc) with the switches of the v9 set (REFCANON: it holds DS4_CARD28A=1 and DS4_DOWN_EARLY=1, that KG4 and KG3 need) + the instruments (INSTR)
# + SWITCHES, the lane off (no STRATA_ONE_LANE: the leg of the key 1a5ee31d7e64f73f). SWITCHES is the CHECK form of one card kernel fusion:
#   KG4  DS4_XQ_PROD=1,DS4_XQ_CHECK=1      KG1  DS4_KVW_FUSE=1,DS4_KVW_CHECK=1      KG3  DS4_TAIL_FUSE=1,DS4_TAIL_CHECK=1
# SEED form (the check must stop the engine, exit 3, the leg fails): add DS4_XQ_SEED=1 / DS4_KVW_SEED=1 / DS4_TAIL_SEED=1 to SWITCHES and read verdict SEED-CAUGHT (key not SAME and a MISMATCH line).
# A check leg compares the fused kernel with the old kernels bit for bit on every call (a difference prints "MISMATCH" and the engine exits 3), and the leg key must stay the reference key.
# Output: one line "CHK TAGX key=<key> ref=1a5ee31d7e64f73f verdict=SAME|DIFFER|SEED-CAUGHT mismatch_lines=<n> check_lines=<n> ok=<True|False>" and a row in $RES/chk-results.tsv.
# PRECONDITION (Mo rule, BUILDER-UPDATES.md 4): the box is free. The job refuses when a DS4_* or STRATA_* variable is set in its environment, or the 1-minute load is 1.0 or more.
# rc: 0 the leg ran and the verdict is SAME (or SEED-CAUGHT for a seed leg); 1 a check failed; 2 the leg did not run as asked or the verdict is DIFFER.
DRY=${INK_DRY:-0}
set -u
NAME=${1:?NAME}; TAGX=${2:?TAGX}; PKG=${3:?PKG}; SW=${4:?SWITCHES}
BW=${BW:-/data/apps/build-dsv41/build-work}; RES=${DS_RES:-/data/apps/build-dsv41/bench-cpulane/results}
LEGS=${LEGS:-$BW/t1_legs.py}; SHA_LEGS=${SHA_LEGS_PIN:-2e94cb58bae87d10}   # (desk test hook SHA_LEGS_PIN)
PY=${JL_PYTHON:-python3}
REFKEY=1a5ee31d7e64f73f; REFPLACE=bb95df2d763dec92
REFCANON="DS4_ROWS26=1,DS4_ROWS27=1,DS4_RING_LEND=1,DS4_ATTN_SPLIT=1,DS4_CTXDRAFT=1,DS4_CTXDRAFT_MAX=4,DS4_CTXDRAFT_MIN=3,DS4_CTXDRAFT_POLICY=1,DS4_STORE_SUMS=0,DS4_STAGE_THP=1,DS4_DIRECT_DMA=0,DS4_IO_PCORES=0,DS4_FLOW_STATS=1,DS4_IO_STATS=1,DS4_TRACE_VRAM=1,DS4_PREP_OVERLAP=1,DS4_LANE_KERN2=2,DS4_EG_LAYER=1,DS4_STORE_GB=55,DS4_CARD28A=1,DS4_DOWN_EARLY=1"
INSTR="DS4_PLACE_HASH=1,DS4_TRACE={p}.route.bin,DS4_CTXDRAFT_LOG={p}.steps.csv,DS4_PROF=1"
OUT=$RES/chk-$NAME
LEGSPEC="u1=$PKG,$REFCANON,$INSTR,$SW"
ts() { printf '%(%T)T' -1; }
fail() { echo "$(ts) FAIL: $*"; exit 1; }
echo "$(ts) job-leg-chk.sh $NAME tag=$TAGX package=$PKG switches=$SW dry=$DRY"
if [ "$DRY" = 1 ]; then
  echo "DRY  step 0: refuse (exit 3) when $OUT holds files; in the package folder sha256sum -c DATA.sha256 (not run in a dry run)"
  echo "DRY  step 1: refuse when DS4_*/STRATA_* is in the environment or the load is 1.0 or more; $LEGS sha16 $SHA_LEGS"
  echo "DRY  step 2: $PY -I -B $LEGS --out $OUT/a $LEGSPEC"
  echo "DRY  step 3: read $OUT/a.json: legs.u1.key against $REFKEY; count the lines MISMATCH and 'check:' under $OUT; print the line CHK ...; add a row to $RES/chk-results.tsv"
  echo "DRY  end: nothing ran"; exit 0
fi
if env | grep -q -E '^(DS4_|STRATA_)'; then fail "a DS4_* or STRATA_* variable is set in the environment"; fi
for i in $(seq 1 24); do read -r l1 _ < "${LOADAVG_FILE:-/proc/loadavg}"; awk -v l="$l1" 'BEGIN{exit !(l<1.0)}' && break; sleep 10; done; awk -v l="$l1" 'BEGIN{exit !(l<1.0)}' || fail "the box is loaded (load1 $l1 after 240 s)"
[ "$(sha256sum < "$LEGS" | cut -c1-16)" = "$SHA_LEGS" ] || fail "$LEGS is not pinned $SHA_LEGS"
D=${ENGINE_DIR:-$HOME/.local/share/strata/install/engine-dsv41}; P=$D/0.1.59-linux-x86_64-cuda-cuda13-$PKG
[ -x "$P/strata-dsv41" ] || fail "no package $P"
( cd "$P" && sha256sum -c --quiet DATA.sha256 ) > /dev/null 2>&1 || { echo "REFUSED: no DATA.sha256 in $P or it does not match (exit 3)"; exit 3; }
if [ -n "$(ls -A "$OUT" 2> /dev/null)" ]; then echo "REFUSED: the result folder $OUT holds files (an old job with this name): a new job name is needed (exit 3)"; exit 3; fi
mkdir -p "$OUT"
nice -n 19 "$PY" -I -B "$LEGS" --out "$OUT/a" $LEGSPEC > "$OUT/legs.out" 2>&1; rc=$?
tail -2 "$OUT/legs.out"
[ -f "$OUT/a.json" ] || fail "no $OUT/a.json (rc $rc)"
MM=$(grep -r -a -h -c "CHECK MISMATCH" "$OUT" 2>/dev/null | awk '{s+=$1} END{print s+0}')
CL=$(grep -r -a -h -c -E "(M4|KG1|KG3) check: " "$OUT" 2>/dev/null | awk '{s+=$1} END{print s+0}')
"$PY" -I -B - "$OUT/a.json" "$TAGX" "$REFKEY" "$RES/chk-results.tsv" "$MM" "$CL" "$SW" <<'PYEOF'
import json, sys
j = json.load(open(sys.argv[1])); tag = sys.argv[2]; ref = sys.argv[3]; mm = int(sys.argv[5]); cl = int(sys.argv[6]); sw = sys.argv[7]
u = j["legs"]["u1"]; key = u.get("key"); ok = bool(u.get("ok"))
seed = "_SEED=1" in sw
if seed:
    verdict = "SEED-CAUGHT" if (mm > 0 and not (ok and key == ref)) else "SEED-MISSED"
else:
    verdict = "SAME" if (ok and key == ref and mm == 0 and cl > 0) else "DIFFER"
print("CHK %s key=%s ref=%s verdict=%s mismatch_lines=%d check_lines=%d ok=%s" % (tag, key, ref, verdict, mm, cl, ok))
open(sys.argv[4], "a").write("%s\t%s\t%s\t%d\t%d\n" % (tag, key, verdict, mm, cl))
sys.exit(0 if verdict in ("SAME", "SEED-CAUGHT") else 2)
PYEOF
exit $?
