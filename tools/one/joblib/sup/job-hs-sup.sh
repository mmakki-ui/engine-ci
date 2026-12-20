#!/usr/bin/env bash
# job-hs-sup.sh JOB [PLAN] [LIBPIN] [rehearse] - Job 5 hot swap card script (Qwen4 <-> Inkling2 via terminal/serve/server.py).
# Calls tools/one/joblib/joblib.sh and hs_sup_driver.py (which delegates shared helpers to one_swap_driver.py).
# Switches:
#   INK_DRY=1 bash job-hs-sup.sh [JOB] [PLAN] [LIBPIN] [rehearse]
#   DRY=1 DESK_RUN=1 bash q_hs_sup.sh
# ASD-STE100.
set -eu
HERE=$(cd "$(dirname "$0")" && pwd)
JL_DIR=${JL_DIR:-$(cd "$HERE/.." && pwd)}
ONE_DIR=${ONE_DIR:-$JL_DIR/one}
REPO_ROOT=${REPO_ROOT:-$(cd "$JL_DIR/../../.." && pwd)}
export JL_DIR ONE_DIR
source "$JL_DIR/joblib.sh"
DRY=${INK_DRY:-0}
JOB=${1:-hs-sup-5}
PLAN=${2:-${PLAN:-$HERE/swap-sup.json}}
[[ "$PLAN" != /* && ! -f "$PLAN" && -f "$HERE/$PLAN" ]] && PLAN="$HERE/$PLAN"
LIBPIN=${3:-${LIBPIN:-bb0ef2ee79326bc5}}
MODE=${4:-}
REH=0
if [ "$MODE" = "rehearse" ] || [ "${REHEARSE:-0}" = "1" ]; then
  REH=1
fi
OUT_BASE=${OUT_BASE:-$HERE/out}
D="python3 -I -B $HERE/hs_sup_driver.py"

if [ "$DRY" = 1 ]; then
  jl_lib_pin "$LIBPIN"
  $D check "$PLAN"
  $D plan "$PLAN"
  echo "DRY  job=$JOB mode=${MODE:-real} out_base=$OUT_BASE rehearse=$REH"
  echo "DRY  card minutes [E]: 3 to 4 min (ESTIMATE: HOTSWAP-DESIGN-F2-15dec.md:332)"
  echo "DRY  pass: 0 writes, 0 server starts, 0 box mutations"
  exit 0
fi

jl_lib_pin "$LIBPIN"
$D check "$PLAN"

SET_FILE=$($D get "$PLAN" pc_state.env_file 2>/dev/null || $D get "$PLAN" engine.set.file 2>/dev/null || echo "$ONE_DIR/set-candidates/adopted-set.inkling2.v17.env")
if [ -f "$SET_FILE" ] && [ "${SKIP_BOX_GUARDS:-0}" != 1 ] && [ "${DESK_RUN:-0}" != 1 ]; then
  SET_VER=$($D get "$PLAN" engine.set.version 2>/dev/null || echo 17)
  SET_PKG=$($D get "$PLAN" engine.set.pkg 2>/dev/null || echo ink-one-v2)
  SET_SHA=$($D get "$PLAN" engine.set.sha16 2>/dev/null || echo ccf929727a29880e)
  canon=$(grep -E "^($(jl_conf set_row_prefixes | tr ' ' '|'))_[A-Z0-9_]+=" "$SET_FILE" 2>/dev/null | tr -d ' \r' | paste -sd, -)
  jl_need_set "$SET_FILE" "$SET_VER" "$SET_PKG" "$canon"
  [ "${JL_SET_SHA16:-}" = "$SET_SHA" ] || jl_refuse "set file sha16 ${JL_SET_SHA16:-?} is not $SET_SHA"
fi
jl_env_clean

if [ "${SKIP_BOX_GUARDS:-0}" != 1 ] && [ "${DESK_RUN:-0}" != 1 ]; then
  jl_box_free
  jl_ram_ok
  Q4_BIN=$($D get "$PLAN" qwen4.bin)
  Q4_BSHA=$($D get "$PLAN" qwen4.bin_sha256)
  INK_BIN=$($D get "$PLAN" inkling2.bin)
  INK_BSHA=$($D get "$PLAN" inkling2.bin_sha256)
  jl_pin "$Q4_BIN" "$Q4_BSHA"
  jl_pin "$INK_BIN" "$INK_BSHA"
  for idx in 0 1; do
    FPATH=$($D get "$PLAN" "qwen4.files.$idx.path")
    FSHA=$($D get "$PLAN" "qwen4.files.$idx.sha256")
    jl_pin "$FPATH" "$FSHA"
  done
  INK_FPATH=$($D get "$PLAN" "inkling2.files.0.path")
  INK_FSHA=$($D get "$PLAN" "inkling2.files.0.sha256")
  jl_pin "$INK_FPATH" "$INK_FSHA"
fi

if [ "${FAKE_FANS_OFF:-0}" = 1 ]; then
  echo "JOB VERDICT: NO DATA (cooler_boost is off; FAKE_FANS_OFF=1)"
  exit 4
fi

if [ "${DESK_RUN:-0}" = 1 ] && ! command -v "${JL_HOSTPROFILE:-host-profile}" >/dev/null 2>&1; then
  JL_HOSTPROFILE=true
  export JL_HOSTPROFILE
fi
jl_preflight_end
jl_tmo sup 1800
jl_out "$OUT_BASE" "$JOB"
JL_FINISHED=0
jl_trap

if [ "${SKIP_FAN_ON:-0}" != 1 ] && [ "${DESK_RUN:-0}" != 1 ]; then
  jl_fans_max || exit $?
fi

echo "job=$JOB out=$OUT plan=$PLAN libpin=$LIBPIN rehearse=$REH"
set +e
jl_leg sup other "${JL_TMO:-1800}" python3 -B "$HERE/hs_sup_driver.py" run "$PLAN" --out "$OUT" --repo-root "$REPO_ROOT"
RC=$?
set -e

if [ "$REH" = 1 ]; then
  JL_BIN=$($D get "$PLAN" qwen4.bin)
  export JL_BIN
  jl_rehearse_end || true
fi

jl_taint || true
( cd "$OUT" && find . -maxdepth 2 -type f ! -name MANIFEST.sha256 | sort | xargs sha256sum > MANIFEST.sha256 )
JL_FINISHED=1
exit "$RC"
