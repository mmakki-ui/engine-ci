#!/usr/bin/env bash
# job-q4-lane-calib.sh JOB [MODE] [TAG] [LIBPIN] - Qwen4 CPU lane chunk calibration job (unit E3 LANE-ROWS, 16 Dec 2026). ASD-STE100.
# Runs as a CPU-only job (card no): builds and runs tools/one/calib/lane/lane_rb_bench.cpp via lane_rb_cmd.sh and writes
# pair-<pc_key>-q4.txt via tools/one/calib/kit/one_calib.py pair q4 with MEASURED rows pair.lane.rb_gu and pair.lane.rb_dn.
# Does not touch GPU, nvidia-smi, host-profile fans, or running engine processes (safe beside card jobs unless USE_ONE_CALIB=1).
# INK_DRY=1: print the DRY plan and exit 0 (nothing runs). Plain DRY=1 is not read (job_lint D3).
# Optional env:
#   Q4_CALIB_TREE    root of the one-engine checkout (default: 4 folders above this script)
#   CALIB_KIT_DIR    folder with one_calib.py, calib_probes.json, one_calib.sh (default: $Q4_CALIB_TREE/tools/one/calib/kit)
#   CALIB_LANE_CMD   command that writes lanebench-lane-rb-*.jsonl into $CALIB_REC_DIR (default: bash $HERE/lane_rb_cmd.sh)
#   Q4_CALIB_ROOT    output root folder (default: /data/apps/qwen4/lane-calib/results)
#   CALIB_IN         calibration root holding results/*calib-pc*/*/records/machine-*.jsonl (default: /data/apps/inkling2)
#   Q4_MACHINE_REC   explicit path to machine-*.jsonl (overrides $CALIB_IN lookup)
#   STRATA_ONE_PC    PC facts file for lane_rb_cmd.sh (default: /data/apps/inkling2/pc/pc-msi-stealth16-a1vig.txt)
#   STRATA_ONE_PAIR  Qwen4 pair file for lane_rb_cmd.sh (default: $Q4_CALIB_TREE/engine/data/one/pair-msi-stealth16-a1vig-q4.txt)
#   USE_ONE_CALIB    set 1 to delegate to one_calib.sh JOB pair TAG LIBPIN (needs idle card and LIBPIN)
# Exit: 0 PASS; 3 REFUSED; 5 NO VERDICT.
set -u
JOB=${1:-q4-lane-calib-1}
MODE=${2:-pair}
TAG=${3:-q4}
LIBPIN=${4:-}
DRY=${INK_DRY:-0}
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
TREE=${Q4_CALIB_TREE:-$(cd "$HERE/../../../.." 2>/dev/null && pwd)}
KIT_DIR=${CALIB_KIT_DIR:-$TREE/tools/one/calib/kit}
LANE_CMD=${CALIB_LANE_CMD:-"bash $HERE/lane_rb_cmd.sh"}
ROOT=${Q4_CALIB_ROOT:-/data/apps/qwen4/lane-calib/results}
IN=${CALIB_IN:-/data/apps/inkling2}
PC_FILE=${STRATA_ONE_PC:-/data/apps/inkling2/pc/pc-msi-stealth16-a1vig.txt}
PAIR_FILE=${STRATA_ONE_PAIR:-$TREE/engine/data/one/pair-msi-stealth16-a1vig-q4.txt}

refuse() { echo "REFUSED: $*"; echo "JOB VERDICT: REFUSED exit 3"; exit 3; }
case "$JOB" in ''|*[!A-Za-z0-9._-]*) refuse "invalid job name [$JOB]" ;; esac
[ "$MODE" = pair ] || refuse "mode [$MODE] must be pair"
case "$TAG" in ''|-*|*[!a-z0-9-]*) refuse "tag [$TAG] must hold a-z, 0-9, - only" ;; esac

if [ "$DRY" = 1 ]; then
  echo "DRY  job: $JOB mode=$MODE tag=$TAG card=no (CPU only, no nvidia-smi, no host-profile fans)"
  echo "DRY  lane_cmd: $LANE_CMD"
  echo "DRY  kit: $KIT_DIR/one_calib.py pair $TAG (or one_calib.sh when USE_ONE_CALIB=1)"
  echo "DRY  env: STRATA_ONE_PC=$PC_FILE STRATA_ONE_PAIR=$PAIR_FILE CALIB_IN=$IN"
  echo "DRY  out: $ROOT/$JOB/$JOB-STAMP/pair-KEY-$TAG.txt MANIFEST.sha256"
  echo "DRY  end: JOB VERDICT PASS / NO VERDICT / REFUSED; nothing ran; exit 0"
  exit 0
fi

[ -f "$KIT_DIR/one_calib.py" ] && [ -f "$KIT_DIR/calib_probes.json" ] || refuse "missing one_calib.py or calib_probes.json in $KIT_DIR"
[ -f "$PC_FILE" ] || refuse "missing STRATA_ONE_PC file: $PC_FILE"
[ -f "$PAIR_FILE" ] || refuse "missing STRATA_ONE_PAIR file: $PAIR_FILE"

if [ "${USE_ONE_CALIB:-0}" = 1 ]; then
  [ -f "$KIT_DIR/one_calib.sh" ] || refuse "missing $KIT_DIR/one_calib.sh"
  [ -n "$LIBPIN" ] || refuse "USE_ONE_CALIB=1 requires LIBPIN as arg 4"
  export CALIB_LANE_CMD="$LANE_CMD"
  export CALIB_IN="$IN"
  export STRATA_ONE_PC="$PC_FILE"
  export STRATA_ONE_PAIR="$PAIR_FILE"
  exec bash "$KIT_DIR/one_calib.sh" "$JOB" "$MODE" "$TAG" "$LIBPIN"
fi

MREC=${Q4_MACHINE_REC:-}
if [ -z "$MREC" ]; then
  MREC=$(ls -1 "$IN/results/"*calib-pc*/*/records/machine-*.jsonl 2>/dev/null | tail -1)
fi
[ -n "$MREC" ] && [ -f "$MREC" ] || { echo "NO VERDICT: no machine-*.jsonl record (set Q4_MACHINE_REC or run calib-pc under $IN/results)"; echo "JOB VERDICT: NO VERDICT exit 5"; exit 5; }

OUT=$ROOT/$JOB/$JOB-$(date +%Y%m%d-%H%M%S)
mkdir -p "$OUT/records" || { echo "NO VERDICT: cannot create $OUT/records"; echo "JOB VERDICT: NO VERDICT exit 5"; exit 5; }
cp "$MREC" "$OUT/records/" || { echo "NO VERDICT: cannot copy machine record $MREC"; echo "JOB VERDICT: NO VERDICT exit 5"; exit 5; }
echo "$JOB" > "$OUT/records/JOB"

export CALIB_REC_DIR="$OUT/records"
export STRATA_ONE_PC="$PC_FILE"
export STRATA_ONE_PAIR="$PAIR_FILE"
nice -n 19 bash -c "$LANE_CMD" > "$OUT/lane.log" 2>&1
lrc=$?
cat "$OUT/lane.log"
if [ "$lrc" != 0 ]; then
  echo "NO VERDICT: lane command exited $lrc"
  echo "JOB VERDICT: NO VERDICT exit 5"
  exit 5
fi

python3 -I -B "$KIT_DIR/one_calib.py" pair "$TAG" "$OUT/records" "$OUT" --job "$JOB" > "$OUT/writer.log" 2>&1
wrc=$?
cat "$OUT/writer.log"
if [ "$wrc" != 0 ]; then
  echo "NO VERDICT: one_calib.py exited $wrc"
  echo "JOB VERDICT: NO VERDICT exit 5"
  exit 5
fi

PFILE=$(ls -1 "$OUT"/pair-*-"$TAG".txt 2>/dev/null | head -1)
[ -n "$PFILE" ] && [ -f "$PFILE" ] || { echo "NO VERDICT: no pair-*-$TAG.txt written in $OUT"; echo "JOB VERDICT: NO VERDICT exit 5"; exit 5; }
if ! grep -q '^VAL|pair\.lane\.rb_gu\.state|MEASURED|' "$PFILE" || ! grep -q '^VAL|pair\.lane\.rb_dn\.state|MEASURED|' "$PFILE" || ! grep -q '^pair\.lane\.rb_gu ' "$PFILE" || ! grep -q '^pair\.lane\.rb_dn ' "$PFILE"; then
  echo "NO VERDICT: pair.lane.rb_gu or pair.lane.rb_dn missing or not MEASURED in $PFILE"
  echo "JOB VERDICT: NO VERDICT exit 5"
  exit 5
fi

grep -E '^(RECORD\|lanebench|VAL\|pair\.lane\.rb_|pair\.lane\.rb_)' "$PFILE"
( cd "$OUT" && find . -type f ! -name 'MANIFEST.sha256*' -print0 | sort -z | xargs -0 sha256sum > MANIFEST.sha256.part && mv MANIFEST.sha256.part MANIFEST.sha256 )
echo "JOB VERDICT: PASS exit 0"
exit 0
