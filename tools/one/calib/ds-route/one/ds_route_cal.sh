#!/bin/bash
# ds_route_cal.sh - CALIB_ROUTE_CMD of the DeepSeek pair job (mode calib-pair-ds of ds_one_job.sh; DS-ROUTECAL, 30 Nov 2026; FABLE-EXEC-FRAMEWORK.md section 66 (b)). ASD-STE100.
# REUSE (Mo rule: leverage, never reinvent): the form of route_cal.sh (the TIMED rule of pin a9fc1406, the REFUSED lines, the rc rule) and the lane calibration of the
#   DeepSeek engine itself (DS4_LANE_CAL: the times file of ds4_pcie.hpp Costs c, oc, p, op, g, disk). The legs are t1_legs.py legs (the pinned leg runner of the job).
# The job calls it ONCE inside its own leg (jl_leg legs-route: timeout, engine stop) with CALIB_JOB, CALIB_REC_DIR and CALIB_ROUTE_KS (not used: the lane timing has no K levels).
# It only measures (rule 20): REPS legs, each with DS4_STREAM=2 (nothing streams) and a fresh times file; then ds_route_probe.py writes the calib_value rows to
#   $CALIB_REC_DIR/calib-route-1.jsonl. A key that the records cannot give has no row (the job scorer: NO VERDICT).
# ENV (all optional; the defaults are the box names of ds_one_job.sh):
#   DS_PKG (dsv41-one-v2)  DS_DIR (~/.local/share/strata/install/engine-dsv41)  DS_REL (0.1.59-linux-x86_64-cuda-cuda13)  DS_LEGS (/data/apps/build-dsv41/build-work/t1_legs.py)
#   DS_SHA_LEGS (2e94cb58bae87d10)  SET_FILE (the set of the job: its DS4_ / STRATA_ONE_ rows go into each leg)  SET_SHA16 (checked when it is given and not 0000000000000000)
#   INK_DRY=1: no engine; the plan and the refusals as lines; the probe runs on DSRC_DRY_LEGS (a fixture folder) when it is given.
# STEP 2 (architect ruling 72, 02:51): the legs of rates_legs (ds_route_probe.json) measure the 2 BOUND rows; ds_rates_probe.py makes a row MEASURED (KEY.state, KEY.source = CALIB_JOB/leg) or it stays BOUND.
# Exit: 0 done (also when the probe says NO VERDICT: the rows are the record); 3 refused; the leg rc when the calibration legs fail.
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
REC=${CALIB_REC_DIR:?CALIB_REC_DIR}; DRY=${INK_DRY:-0}
PKG=${DS_PKG:-dsv41-one-v2}; DDIR=${DS_DIR:-$HOME/.local/share/strata/install/engine-dsv41}; REL=${DS_REL:-0.1.59-linux-x86_64-cuda-cuda13}
LEGS=${DS_LEGS:-/data/apps/build-dsv41/build-work/t1_legs.py}; SHAL=${DS_SHA_LEGS:-2e94cb58bae87d10}
SETF=${SET_FILE:-/data/apps/inkling2/one/set-candidates/adopted-set.dsv41.v10.env}
BIN=$DDIR/$REL-$PKG/strata-dsv41
PY=${JL_PYTHON:-python3}
J=$HERE/ds_route_probe.json
refuse() { if [ "$DRY" = 1 ]; then echo "NOTE (dry) REFUSED: $1"; else echo "REFUSED: $1"; exit 3; fi; }
for f in "$HERE/ds_route_probe.py" "$HERE/ds_rates_probe.py" "$J" "$HERE/route_probe.py"; do [ -e "$f" ] || { echo "REFUSED: missing $f"; exit 3; }; done
# the TIMED rule of route_cal.sh (pin a9fc1406): the TIMED file of the OWN job is not a refusal; a TIMED file of ANOTHER job (or CALIB_JOB unset) refuses
if [ -e "$HOME/bench/TIMED" ]; then
  TJ=$(cut -d" " -f1 "$HOME/bench/TIMED" 2> /dev/null)
  [ -n "$TJ" ] && [ "$TJ" = "${CALIB_JOB:-}" ] || { echo "REFUSED: ~/bench/TIMED names $TJ, not this job (CALIB_JOB ${CALIB_JOB:-unset}): the box is not free"; exit 3; }
fi
[ -x "$BIN" ] || refuse "no package binary $BIN"
for s in DS4_LANE_CAL DS4_STREAM; do [ -x "$BIN" ] && { grep -a -q -F "$s" "$BIN" || refuse "the binary $BIN has no string $s: the lane calibration is not in it"; }; done
# (MERGE3) a binary without the lane still holds the old names: it prints "is ignored" for each (ds4_stream_retired.hpp). Its own line is the proof that no lane is there.
[ -x "$BIN" ] && grep -a -q -F "the DeepSeek decode stream lane is removed" "$BIN" && refuse "the binary $BIN has no decode stream lane (removed 14 Dec 2026): a lane calibration measures nothing"
[ -r "$LEGS" ] && [ "$(sha256sum < "$LEGS" | cut -c1-16)" = "$SHAL" ] || refuse "$LEGS is missing or not pinned $SHAL"
[ -r "$SETF" ] || refuse "set file $SETF is not readable"
if [ -r "$SETF" ] && [ -n "${SET_SHA16:-}" ] && [ "$SET_SHA16" != 0000000000000000 ]; then
  [ "$(sha256sum < "$SETF" | cut -c1-16)" = "$SET_SHA16" ] || refuse "set file sha16 $(sha256sum < "$SETF" | cut -c1-16) is not $SET_SHA16"
fi
[ "$(env | grep -c '^DS4_' || true)" = 0 ] || refuse "the job environment carries DS4_* variables (the legs set their own)"
mapfile -t RD < <("$PY" -I -B -c 'import json,sys; d=json.load(open(sys.argv[1])); print(int(d["reps"])); print(" ".join(d["drop_rows"])); print(d["leg_rows"]); print(d["rates_legs"])' "$J" | tr -d '\r')
[ "${#RD[@]}" = 4 ] || { echo "REFUSED: $J is not readable (reps, drop_rows, leg_rows, rates_legs)"; exit 3; }
REPS=${RD[0]}; DROPS=${RD[1]}; ADD=${RD[2]}; RATES=${RD[3]}
C=""
if [ -r "$SETF" ]; then
  while IFS= read -r w; do
    k=${w%%=*}; skip=0
    for d in $DROPS; do [ "$k" = "$d" ] && skip=1; done
    [ "$skip" = 1 ] || C="$C,$w"
  done < <(grep -E "^(DS4|STRATA_ONE)_[A-Z0-9_]+=" "$SETF" | tr -d ' \r')
fi
C=${C#,}; SIDE="$PKG${C:+,$C},$ADD"
CND=$(printf '%s
' "$C" | tr ',' '
' | grep -v '^DS4_CTXDRAFT' | paste -sd, -)   # the set rows without the draft rows (the t_row legs set their own window)
# STEP 2 (ruling 72): the legs that measure the 2 BOUND rates. A t_row leg runs only when the binary prints rows/call (the GAP-RS field); a t_link leg only when it has DS4_STREAM_ZC.
RL=""; RN=""
for w in $RATES; do
  lab=${w%%=*}; rows=${w#*=}
  case "$lab" in
    r*) [ -x "$BIN" ] && grep -a -q -F "rows/call" "$BIN" || { RN="$RN $lab(no rows/call field: t_row stays BOUND)"; continue; }; RL="$RL $lab=$PKG${CND:+,$CND},$rows" ;;
    z*) [ -x "$BIN" ] && grep -a -q -F "DS4_STREAM_ZC" "$BIN" || { RN="$RN $lab(no DS4_STREAM_ZC: t_link stays BOUND)"; continue; }; RL="$RL $lab=$PKG${C:+,$C},$rows" ;;
  esac
done
case "$SIDE" in *' '*) refuse "a set row holds a space: t1_legs.py splits a leg on commas only" ;; esac
P=$REC/route-legs/ds; L=""
for i in $(seq 1 "$REPS"); do L="$L c$i=$SIDE"; done
echo "route legs (DeepSeek lane calibration): $REPS legs on $PKG, set $(basename "$SETF") without [$DROPS], plus $ADD"
if [ "$DRY" = 1 ]; then
  echo "DRY  legs: $PY -I -B $LEGS --out $P$L" | cut -c1-600
  echo "DRY  probe: $PY -I -B $HERE/ds_route_probe.py fit $REC/route-legs --out $REC/calib-route-1.jsonl"
  if [ -n "${DSRC_DRY_LEGS:-}" ]; then mkdir -p "$REC"; "$PY" -I -B "$HERE/ds_route_probe.py" fit "$DSRC_DRY_LEGS" --out "$REC/calib-route-1.jsonl"; echo "DRY  probe rc $?"; fi
  echo "DRY  rates legs:${RL:- none}${RN:+; not run:$RN}" | cut -c1-600
  if [ -n "${DSRC_DRY_RATES:-}" ]; then
    "$PY" -I -B "$HERE/ds_rates_probe.py" trow "$DSRC_DRY_RATES" --job "${CALIB_JOB:-dry}" --out "$REC/calib-route-1.jsonl"; echo "DRY  trow rc $?"
    "$PY" -I -B "$HERE/ds_rates_probe.py" tlink "$DSRC_DRY_RATES" --job "${CALIB_JOB:-dry}" --out "$REC/calib-route-1.jsonl"; echo "DRY  tlink rc $?"
  fi
  exit 0
fi
rm -rf "$REC/route-legs"; mkdir -p "$REC/route-legs"
# shellcheck disable=SC2086
"$PY" -I -B "$LEGS" --out "$P" $L > "$REC/route-legs/legs.log" 2>&1
rc=$?
[ "$rc" = 0 ] || { echo "route legs FAIL rc $rc (read $REC/route-legs/legs.log)"; exit "$rc"; }
"$PY" -I -B "$HERE/ds_route_probe.py" fit "$REC/route-legs" --out "$REC/calib-route-1.jsonl"
[ -n "$RN" ] && echo "rates legs not run:$RN"
if [ -n "$RL" ]; then
  rm -rf "$REC/rates-legs"; mkdir -p "$REC/rates-legs"
  # shellcheck disable=SC2086
  "$PY" -I -B "$LEGS" --out "$REC/rates-legs/ds" $RL > "$REC/rates-legs/legs.log" 2>&1
  rc=$?
  if [ "$rc" = 0 ]; then
    "$PY" -I -B "$HERE/ds_rates_probe.py" trow "$REC/rates-legs" --job "${CALIB_JOB:-unset}" --out "$REC/calib-route-1.jsonl"
    "$PY" -I -B "$HERE/ds_rates_probe.py" tlink "$REC/rates-legs" --job "${CALIB_JOB:-unset}" --out "$REC/calib-route-1.jsonl"
  else echo "rates legs FAIL rc $rc (read $REC/rates-legs/legs.log): the 2 rows stay BOUND"; fi
fi
exit 0
