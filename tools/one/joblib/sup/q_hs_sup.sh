#!/usr/bin/env bash
# q_hs_sup.sh - Go-script for HS-KIT-SUP (Job 5: Qwen4 <-> Inkling2 supervisor switch via terminal/serve/server.py).
# Desk-only release; no box upload or card execution unless REHEARSE/DESK_RUN=0 explicitly invoked on a configured host.
# Usage:
#   DRY=1 DESK_RUN=1 bash q_hs_sup.sh
#   DRY=1 DESK_RUN=1 REHEARSE=1 bash q_hs_sup.sh
#   INK_DRY=1 bash job-hs-sup.sh [JOB] [PLAN] [LIBPIN] [rehearse]
# ASD-STE100.
set -eu
HERE=$(cd "$(dirname "$0")" && pwd)
JL_DIR=${JL_DIR:-$(cd "$HERE/.." && pwd)}
PLAN=${PLAN:-$HERE/swap-sup.json}
LIBPIN=${LIBPIN:-d9047eee6c4fabd0}
KIT_MAP=/data/apps/qwen4/kit-hs-sup-r0

REH=${REHEARSE:-0}
if [ "$REH" = 1 ]; then
  JOB=hs-sup-5-reh
  FIELD=$HERE/hs-sup-5-reh.fields.json
  MODE=rehearse
else
  JOB=hs-sup-5
  FIELD=$HERE/hs-sup-5.fields.json
  MODE=real
fi

if [ "${DESK_RUN:-0}" != 1 ] && [ "${DRY:-0}" != 1 ] && [ "${INK_DRY:-0}" != 1 ]; then
  echo "REFUSED: HS-KIT-SUP is desk-only (use DRY=1 DESK_RUN=1 bash q_hs_sup.sh)" >&2
  exit 3
fi

echo "DESK_RUN: job=$JOB mode=$MODE plan=$PLAN libpin=$LIBPIN dry=${DRY:-${INK_DRY:-0}}"
( cd "$HERE" && sha256sum -c --quiet KIT.sha256 ) || { echo "FAIL: KIT.sha256"; exit 1; }
( cd "$JL_DIR" && sha256sum -c --quiet JOBLIB.SHA256 ) || { echo "FAIL: JOBLIB.SHA256"; exit 1; }

PIN=$(sha256sum "$JL_DIR/JOBLIB.SHA256" | cut -c1-16)
[ "$PIN" = "$LIBPIN" ] || { echo "FAIL: libpin $PIN != $LIBPIN"; exit 1; }

python3 -I -B "$JL_DIR/job_lint.py" script "$HERE/job-hs-sup.sh"
python3 -I -B "$JL_DIR/job_lint.py" fields "$FIELD" --map "$KIT_MAP=$HERE"
python3 -I -B "$JL_DIR/pred_gate.py" "$FIELD" --map "$KIT_MAP=$HERE"
python3 -I -B "$HERE/hs_sup_driver.py" check "$PLAN"
python3 -I -B "$HERE/hs_sup_driver.py" plan "$PLAN"

if [ "$REH" = 1 ]; then
  INK_DRY=1 bash "$HERE/job-hs-sup.sh" "$JOB" "$PLAN" "$LIBPIN" rehearse
else
  INK_DRY=1 bash "$HERE/job-hs-sup.sh" "$JOB" "$PLAN" "$LIBPIN"
fi

echo "DESK_RUN end: rc 0 (estimated card time: 3 to 4 min [E], HOTSWAP-DESIGN-F2-15dec.md:332)"
exit 0
