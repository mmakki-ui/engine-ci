#!/bin/bash
# one_calib.sh JOB MODE TAG LIBPIN - the calibration job of the one product (WP14, 29 Nov 2026). ASD-STE100. Written on the job library.
# MODE: pc (TAG is -) | pair (TAG names the pair; it only names the output file). The job name, the mode and the tag come from the fields file (data).
# No PC name, no model name and no box path is in this file: every path is relative to this script or comes from the environment.
# THE JOB ONLY MEASURES: the probes put their records in OUT/records. one_calib.py (the data: calib_probes.json) writes the PC file or the
#   pair file. A probe with no record gives a NOVERDICT row in the file and a fault row (NO VERDICT) in rows.tsv. It never gives a default.
# Box input (env; the job leaves a probe out when its command is not set, and the writer then says NOVERDICT):
#   CALIB_SSD_FILE   a big file for the O_DIRECT read of machine_probe --ssd (read only)
#   CALIB_AB_CMD     ONE short read job for the engine under test. It prints the read time in ms as its LAST line and takes the switch from its
#                    environment (AXIS 1: the core switch STRATA_ONE_STAGE, set by this job from calib_probes.json "arms"; the alias rows
#                    of wp2/one-alias.rows.wp2.txt map the old names, by key). Legs: for each A/B probe of the table, ABBA (on, off, off, on),
#                    8 legs, [E] 1 to 2 card min a leg = 8 to 16 card min. The box supplies this command for each engine: [U] not written.
#   CALIB_LANE_CMD, CALIB_ROUTE_CMD, CALIB_SPLIT_CMD (pair mode)  each command writes its record file into the folder named by $CALIB_REC_DIR:
#                    lanebench-*.jsonl (rows kind lane_kern2, the d6 form; rows kind lane_rb for a pair tag that names the probe lane_rb in
#                    calib_probes.json modes.pair.tags: the 2 rows pair.lane.rb_gu and pair.lane.rb_dn, U-LANE-ROWS; the command is
#                    tools/one/calib/lane/lane_rb_cmd.sh), calib-route-*.jsonl and calib-split-*.jsonl (rows kind calib_value).
#                    The probe list of a pair file comes from the table (modes.pair.tags[TAG], else modes.pair.probes); the line PROBES= below is the old list for the dry message.
# INK_DRY=1: the plan and every refusal; nothing runs; exit 0.
set -u
JOB=${1:?job name}; MODE=${2:?pc | pair}; TAG=${3:?tag (- for pc)}; LIBPIN=${4:-}
DRY=${INK_DRY:-0}
HERE=$(cd "$(dirname "$0")" && pwd)
JL_DIR=${JL_DIR:-$(cd "$HERE/../joblib" 2> /dev/null && pwd)}
. "$JL_DIR/joblib.sh" || { echo "REFUSED: no job library $JL_DIR/joblib.sh (exit 3)"; exit 3; }
CALIB_DIR=${CALIB_DIR:-$HERE}
IN=${CALIB_IN:-$(cd "$HERE/.." && pwd)}
KIT=${CALIB_KIT:-$HOME/bench/suite/tools}
case "$MODE" in
  pc) PROBES="facts ram ssd h2d gpu_cc free_2m power direct_dma io_pcores" ;;
  pair) PROBES="lane route split"; case "$TAG" in -* | *[!a-z0-9-]* | "") echo "REFUSED: the pair tag $TAG holds a-z, 0-9 and - only (exit 3)"; exit 3 ;; esac ;;
  *) echo "REFUSED: mode $MODE is not pc or pair (exit 3)"; exit 3 ;;
esac
JL_FAMILY=calib   # PREREQ-P1 v3 (30 Nov 02:0x; one-calib-pc-6 exit 5): an empty family made score.py fail the detection (no mode.json; FAMILY_KEYS know only b1xx names). "calib" is in the --family list of score.py (pin 355d)

# ---- G0
jl_lib_pin "$LIBPIN"
[ -f "$CALIB_DIR/one_calib.py" ] && [ -f "$CALIB_DIR/calib_probes.json" ] || jl_refuse "no one_calib.py or calib_probes.json in $CALIB_DIR"
[ -x "$KIT/machine_probe.sh" ] || [ "$MODE" != pc ] || jl_refuse "no $KIT/machine_probe.sh"
[ "$MODE" != pc ] || [ -z "${CALIB_SSD_FILE:-}" ] || [ -f "$CALIB_SSD_FILE" ] || jl_refuse "CALIB_SSD_FILE $CALIB_SSD_FILE is not a file"
# PREREQ-P1 v2 (30 Nov 01:5x; box fault one-calib-pc-5 01:50:24): the queue runner writes ~/bench/TIMED for THIS job (card=yes), and the 1-minute load stays
#   over 1.00 for minutes after a build. The old precheck (one_calib.py precheck --timed, load1) refused the job itself. The box check is now the one of the job
#   library, the same for every job: jl_box_free (instant CPU idle over 2 s, MemAvailable, no engine, card free; load1 only when /proc/stat is not readable).
#   The TIMED file is not a box-free signal here: it marks the timed job that runs, and that job is this one.
BF=$(jl_box_free 2>&1) || jl_refuse "the box is not free: ${BF:-jl_box_free rc not 0} (jl_box_free of the job library)"
if [ "$DRY" = 1 ]; then
  echo "DRY  G0: the box is free (precheck); the library pin; one_calib.py and calib_probes.json; for pc: machine_probe.sh and the ssd file; the card is free"
  echo "DRY  start: result folder; OUT/records; the probes of mode $MODE: $PROBES (the A/B probes only when CALIB_AB_CMD is set: 8 legs each, [E] 8 to 16 card min); a probe with no command is left out (NOVERDICT in the file)"
  echo "DRY  end: one_calib.py writes OUT/<file>; rows.tsv: one fault row NO VERDICT for each NOVERDICT; score.py gives the JOB VERDICT line"
  exit 0
fi
jl_card_free || jl_refuse "the card is not free (a probe needs an idle card)"
jl_out "$IN/results" "$JOB"; jl_trap
# PREREQ-P1 v3: OUT/mode.json in the form of mode_json of ink_one_job.sh (python writes the JSON from the arguments). score.py one_rows_for reads it: mode "calib-..." = one_calib_rows
python3 -I -B -c 'import json,sys; json.dump({"job": sys.argv[2], "mode": "calib-" + sys.argv[3], "lib_pin": sys.argv[4], "rehearse": False}, open(sys.argv[1], "w"))' "$OUT/mode.json" "$JOB" "$MODE" "$LIBPIN"
calib_json() {   # PREREQ-P1 v3: OUT/calib.json from the VAL rows of the written file (joblib.py calib-json; a value that is not a number is left out; no default value)
  local f; : > "$OUT/probes.tsv"
  for f in "$OUT"/pc-*.txt "$OUT"/pair-*.txt; do [ -f "$f" ] && python3 -I -B "$CALIB_DIR/one_calib.py" ownvals "$f" >> "$OUT/probes.tsv"; done   # v4: the OWN keys only (calib_keys.json, architect 53 point 3)
  python3 -I -B "$JL_DIR/joblib.py" calib-json "$OUT" "$OUT/probes.tsv" > /dev/null 2>&1 || echo "calib.json: not written"
}
export CALIB_REC_DIR=$OUT/records
CBP=$(python3 -I -B "$CALIB_DIR/one_calib.py" reader cooler_boost 2> /dev/null) && [ -n "$CBP" ] && JL_COOLER=$CBP   # the state file path is data (calib_probes.json power_readers)
jl_fans_max   # checklist item 17: fans max for the job; the cooler state is a record
mkdir -p "$CALIB_REC_DIR"; echo "$JOB" > "$CALIB_REC_DIR/JOB"
calib_value() {   # calib_value KEY VALUE UNIT PROBE -> one calib_value row
  printf '{"kind": "calib_value", "key": "%s", "value": "%s", "unit": "%s"}\n' "$1" "$2" "$3" >> "$CALIB_REC_DIR/calib-$4-1.jsonl"
}
if [ "$MODE" = pc ]; then
  MP=("$KIT/machine_probe.sh" --ram --h2d --out "$CALIB_REC_DIR/machine-$(date +%Y%m%d-%H%M%S).jsonl")
  [ -n "${CALIB_SSD_FILE:-}" ] && MP+=(--ssd "$CALIB_SSD_FILE")
  jl_leg machine_probe other 900 nice -n 19 "${MP[@]}" > "$OUT/machine_probe.log" 2>&1 || jl_row "machine_probe" fault "NO VERDICT" "machine_probe.sh gave rc $? (see machine_probe.log)"
  if [ -n "${CALIB_AB_CMD:-}" ]; then
    for PB in direct_dma io_pcores; do
      REP=0
      for ARM in on off off on; do
        REP=$((REP + 1)); EV=$(python3 -I -B "$CALIB_DIR/one_calib.py" env "$PB" "$ARM") || { jl_row "ab-$PB" fault "NO VERDICT" "no arm value for $PB in the table"; break; }
        jl_leg "ab-$PB-$ARM-$REP" other 900 env "$EV" bash -c "$CALIB_AB_CMD" > "$OUT/ab-$PB-$ARM-$REP.log" 2>&1 || { jl_row "ab-$PB-$ARM-$REP" fault "NO VERDICT" "the leg gave rc $?"; continue; }
        MS=$(tail -1 "$OUT/ab-$PB-$ARM-$REP.log" | tr -d ' ')
        printf '{"kind": "calib_ab", "key": "pc.verdict.%s", "arm": "%s", "rep": %s, "read_ms": "%s"}\n' "$PB" "$ARM" "$REP" "$MS" >> "$CALIB_REC_DIR/calib-ab-$PB-1.jsonl"
      done
    done
  fi
  CC=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2> /dev/null | head -1 | tr -d ' ')
  [ -n "$CC" ] && calib_value pc.gpu.0.cc "$CC" "" gpu_cc
  F2M=$(awk '$1 == "Node" && NF >= 15 {n += $14 + 2 * $15} END {if (NR > 0) print n + 0}' /proc/buddyinfo 2> /dev/null)
  [ -n "$F2M" ] && calib_value pc.mem.free_2m_blocks "$F2M" "blocks" free_2m
  # the power state of record (A7, jl_pc_state reads power.<name> rows): the fans-max state of checklist item 17, read after jl_fans_max
  CB=$(cat "${JL_COOLER:-/dev/null}" 2> /dev/null | tr -d '
 ')
  [ -n "$CB" ] && calib_value pc.power.cooler_boost "$CB" "" power
  CL=$(${JL_NVSMI:-nvidia-smi} --query-gpu=clocks.max.sm --format=csv,noheader,nounits 2> /dev/null | head -1 | tr -d ' 
')
  [ -n "$CL" ] && [ "$CL" = "${JL_GPU_MAXCLK:-}" ] && CL=none
  [ -n "$CL" ] && calib_value pc.power.gpu_clock_lock "$CL" "" power
else
  [ -n "${CALIB_LANE_CMD:-}" ] && { jl_leg lane other 1800 bash -c "$CALIB_LANE_CMD" > "$OUT/lane.log" 2>&1 || jl_row "lane" fault "NO VERDICT" "the lane probe gave rc $?"; }
  [ -n "${CALIB_ROUTE_CMD:-}" ] && { jl_leg route other 1800 bash -c "$CALIB_ROUTE_CMD" > "$OUT/route.log" 2>&1 || jl_row "route" fault "NO VERDICT" "the route probe gave rc $?"; }
  [ -n "${CALIB_SPLIT_CMD:-}" ] && { jl_leg split other 900 bash -c "$CALIB_SPLIT_CMD" > "$OUT/split.log" 2>&1 || jl_row "split" fault "NO VERDICT" "the split probe gave rc $?"; }
  # a pair file needs the facts of the PC: the machine records of the newest pc job go beside the pair records
  LAST=$(ls -d "$IN/results/"*calib-pc*/*/records 2> /dev/null | tail -1)
  [ -n "$LAST" ] && cp "$LAST"/machine-*.jsonl "$CALIB_REC_DIR"/ 2> /dev/null
fi
if [ "$MODE" = pc ]; then WARGS=(pc "$CALIB_REC_DIR" "$OUT"); else WARGS=(pair "$TAG" "$CALIB_REC_DIR" "$OUT"); fi
python3 -I -B "$CALIB_DIR/one_calib.py" "${WARGS[@]}" > "$OUT/writer.log" 2>&1; WRC=$?
cat "$OUT/writer.log"
if [ "$WRC" != 0 ]; then jl_row "writer" fault "NO VERDICT" "one_calib.py gave rc $WRC: $(tail -1 "$OUT/writer.log")"; calib_json; jl_finish; fi
for F in "$OUT"/pc-*.txt "$OUT"/pair-*.txt; do
  [ -f "$F" ] || continue
  python3 -I -B "$CALIB_DIR/one_calib.py" rows "$F" | while IFS=$'\t' read -r N C W T; do jl_row "$N" "$C" "$W" "$T"; done
  python3 -I -B "$CALIB_DIR/one_calib.py" rows "$F" | awk -F'\t' '$1 == "calib owed" {print $4}'   # v4: the OWED line (count + names) in the log (architect 53 point 4)
done
calib_json
jl_finish
