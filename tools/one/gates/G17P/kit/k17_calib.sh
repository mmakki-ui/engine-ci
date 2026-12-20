#!/bin/bash
# k17_calib.sh JOB LEG OUTD SETFILE PKG - the body of the calib leg of ds_k17_gate.sh (SWK, FABLE-EXEC-5DEC.md:28). ASD-STE100. NOT RUN on the box.
# It is a file of its own, so a desk test can run it with stub tools (DSG_CALIB_DIR, DSG_CALIB_TOOLS, DSG_PC_RECORDS, DSG_CALIB_SHA). The caller does the engine stop and the orphan check after it.
# REUSE: ds_one_job.sh calib_pair (:259-265) and calib_pairlane (:266-272): all machine-*.jsonl of the LAST records folder, the writer, lane_map.py with --bytes when PAIRLANE_BYTES is given.
# Env: DS_DIR DS_REL (the engine folder), CALDIR CALTOOLS CALPC CALRECD CALSH CALTMO PAIRLANE_BYTES (all set by the caller). Writes OUTD/LEG.rc and OUTD/pair-lane.rc (the lane_map.py rc; the leg rc stays 0, the pair file is written; ds_one_job.sh:268-271 keeps the rc and the NO VERDICT text). Exit = the leg rc (0 = pair file written).
set -u
JOB=${1:?job}; L=${2:?leg}; OUTD=${3:?out}; SF=${4:?set file}; PKG=${5:?pkg}
CALDIR=${CALDIR:?}; CALTOOLS=${CALTOOLS:?}; CALPC=${CALPC:?}; CALRECD=${CALRECD:?}; CALSH=${CALSH:?}; CALTMO=${CALTMO:?}
CR="$OUTD/$L.records"; rm -rf "$CR"; mkdir -p "$CR"; lrc=0
if [ -r "$CALDIR/ds_route_cal.sh" ] && [ "$(sha256sum < "$CALDIR/ds_route_cal.sh" | cut -c1-16)" = "$CALSH" ] && [ -r "$CALTOOLS/one_calib.py" ] && [ -r "$CALTOOLS/lane_map.py" ]; then
  CALIB_JOB="$JOB" CALIB_REC_DIR="$CR" SET_FILE="$SF" SET_SHA16="$(sha256sum < "$SF" | cut -c1-16)" DS_PKG="$PKG" DS_DIR="${DS_DIR:-}" DS_REL="${DS_REL:-}" \
    timeout -k 60 "$CALTMO" bash "$CALDIR/ds_route_cal.sh" 2>&1 | tee "$OUTD/$L.log" | grep -a -E "REFUSED|route legs|rates legs|FAIL"
  lrc=${PIPESTATUS[0]}
  # the machine record gives the PC key (one-calib-pair-ds-5 had none): all machine-*.jsonl of the LAST records folder, as ds_one_job.sh:262-263
  last=$(ls -d $CALRECD 2> /dev/null | tail -1)
  [ -n "$last" ] && cp "$last"/machine-*.jsonl "$CR"/ 2> /dev/null
  if [ "$lrc" = 0 ] && ! ls "$CR"/machine-*.jsonl > /dev/null 2>&1; then echo "CALIB FAULT: no machine record in the last records folder of $CALRECD: the writer has no PC key (cause of one-calib-pair-ds-5)" | tee -a "$OUTD/$L.log"; lrc=4; fi
  if [ "$lrc" = 0 ]; then
    python3 -I -B "$CALTOOLS/one_calib.py" pair ds "$CR" "$OUTD" > "$OUTD/$L.writer.log" 2>&1; lrc=$?
    PF=$(ls "$OUTD"/pair-*-ds.txt 2> /dev/null | tail -1)
    [ "$lrc" = 0 ] && [ -z "$PF" ] && { echo "CALIB FAULT: the writer gave rc 0 and no pair file" | tee -a "$OUTD/$L.log"; lrc=5; }
    [ "$lrc" = 0 ] && { python3 -I -B "$CALTOOLS/lane_map.py" row --pair "$PF" --pc "$CALPC" --engine ds4 ${PAIRLANE_BYTES:+--bytes "$PAIRLANE_BYTES"} --out "$OUTD/pair-lane.facts" > "$OUTD/pair-lane.out" 2>&1; echo "$?" > "$OUTD/pair-lane.rc"; }
    [ -z "${PAIRLANE_BYTES:-}" ] && echo "CALIB NOTE: PAIRLANE_BYTES is not given: lane_map.py gives NO VERDICT for ds4 (ds_one_job.sh:261); the pair file is still written" | tee -a "$OUTD/$L.log"
  fi
else echo "CALIB FAULT: no readable ds_route_cal.sh pinned $CALSH in $CALDIR, or no one_calib.py / lane_map.py in $CALTOOLS" | tee "$OUTD/$L.log"; lrc=3; fi
echo "$lrc" > "$OUTD/$L.rc"; exit "$lrc"
