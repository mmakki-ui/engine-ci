#!/bin/bash
# kitab_job.sh JOB LEG PKG_A PKG_B [MODE] (unit KIT-AB, 14 Dec 2026; unit KIT-G4, 15 Dec 2026: the mode rehB, the kit of the one loop, the trace rule). ASD-STE100. ONE queue card job = the DeepSeek pass line of
# CORE-REDESIGN-14dec.md section 6.1 for ONE leg. Queue form: script prestep_then.sh, args: kitab_job.sh JOB LEG PKG_A PKG_B [MODE].
#   LEG   a = the kit leg ds-smoke-b7 (3 long + 3 short prompts, temperature 0, 64 tokens, 1 session)
#         b = 2 sessions: warm-up + the dsv41-v1 measure split as 2 streams with fixed token counts (dsv41_warm_once5.py two, sess_caps2.json)
#         c = long context: warm-up (long-v1 learn split) + one 111K read and 64-token answer of dsv41-ctx128-v1 (dsv41_warm_once5.py main)
#         probe (D-SPEED, SPEED-GATE-KEEP-RULING.md 6.4): same warm-up and order 1:A 2:A 3:B ..., with --phase probe3 after 3:B (early-PASS when 3B <= worst(1A,2A) on all decisive values; otherwise continues 4:A..8:A and set 2 if needed).
#   PKG_A = the baseline (the tip), PKG_B = the candidate: packages dsv41-one-y-<tag> of engine-dsv41. Calibration: PKG_B = PKG_A.
#   MODE  full (default): warm runs W1 and W2 (PKG_A, not scored; W1 keeps the read trace when its binary has a reader of DS4_READ_TRACE_OUT; W3 only when W1 and W2 do not hold the same
#         leg class N or T, CARD-KIT-RULES.md rule 6), then the 8 starts A A B A B A B A; when a value fails in that set, a second set
#         of 8 starts in the same order (a FAIL is recorded only when the value fails in both sets). reh: one run only (rehearsal).
#         rehB (unit KIT-G4, INT14-CARD-r0.md:154): one start of side B (W1 on PKG_B, no trace rows), parsed: a rehearsal of the
#         candidate (the faults of its set and of its log lines show in minutes of card time, not in the 41 minutes of the full job).
#         lock (unit KIT-AB-LOCK, ruling PASSLINE-P1-15dec.md 4.1): append the lock starts to the EXISTING folder of the job JOB (in this kit or in
#         another kit folder of the box): the old runs are parsed again with this scorer, then FA on PKG_A and FB on PKG_B (the load and the sets
#         of the lock row of the leg, kitab_legs.sh), then FA2 on PKG_A when FB differs from FA. A leg without a lock row refuses this mode.
# The full job runs the same lock starts when the scorer asks for them: exit 11 (NEED_LOCK: the runs A differ) = FA and FB, exit 12 (NEED_LOCK_CTRL:
# FB differs from FA) = FA2 (score_lock). A repeating tip needs 0 extra starts.
# Before EACH start: the files that a run reads leave the page cache (`dd iflag=nocache count=0`, no root; kitab_drop.py gives the proof),
# the card is at or under 55 C (at most 600 s), and the run takes a new slot folder and a fresh frozen profile (the leg tools do that).
# INK_DRY=1: print the plan (the starts in their order) and stop; nothing runs, no fan command.
# Exit: 0 PASS (or rehearsal parsed), 1 FAIL, 2 FAULT (the baseline does not repeat and the lock gives no proof), 3 REFUSED, 4 NO DATA,
# 10 REPEAT (mode lock only: the first set fails, the second set is not part of the mode lock).
set -u
DRY=${INK_DRY:-0}
HERE=$(cd "$(dirname "$0")" && pwd)
usage() { echo "usage: kitab_job.sh JOB a|b|c PKG_A PKG_B [full|probe|reh|rehB|lock]"; }
[ $# -eq 4 ] || [ $# -eq 5 ] || { usage; exit 3; }
JOB=$1; LEG=$2; PKGA=$3; PKGB=$4; MODE=${5:-full}
say() { echo "$(date +%T) $JOB: $*"; }
refuse() { say "REFUSED: $*"; echo "JOB VERDICT: REFUSED exit 3"; exit 3; }
case "$LEG" in a|b|c) ;; *) refuse "leg [$LEG] is not a, b or c" ;; esac
case "$MODE" in full|probe|reh|rehB|lock) ;; *) refuse "mode [$MODE] is not full, probe, reh, rehB or lock" ;; esac
for p in "$PKGA" "$PKGB"; do case "$p" in dsv41-one-y-[a-z0-9]*) ;; *) refuse "package [$p] is not dsv41-one-y-<tag>" ;; esac; done
# the leg table (kitab_legs.sh: the lock rows). The kit files are checked first when the job runs for real (the dry run has no LEG.sha256).
[ "$DRY" = 1 ] || ( cd "$HERE" && sha256sum -c --quiet LEG.sha256 ) > /dev/null 2>&1 || refuse "the kit files of $HERE fail LEG.sha256"
. "$HERE/kitab_legs.sh"
LROW="LOAD=$(lock_field LOAD "$LEG") SETS=$(lock_field SETS "$LEG") WIN=$(lock_field WIN "$LEG")"
case "$LROW" in *=" "*|*=) LROW= ;; esac      # one field empty = no lock row (the scorer reads the same fields)
[ "$MODE" != lock ] || [ -n "$LROW" ] || refuse "leg $LEG has no lock row in kitab_legs.sh: the mode lock needs it"
# the starts: RUN:SIDE. W1, W2 are the warm runs.
if [ "$MODE" = reh ]; then WARM="W1:A"; PLAN=; elif [ "$MODE" = rehB ]; then WARM="W1:B"; PLAN=; elif [ "$MODE" = lock ]; then WARM=; PLAN=; else WARM="W1:A W2:A"; PLAN="1:A 2:A 3:B 4:A 5:B 6:A 7:B 8:A"; fi
REPEAT="9:A 10:A 11:B 12:A 13:B 14:A 15:B 16:A"
pkg_of() { [ "$1" = A ] && echo "$PKGA" || echo "$PKGB"; }
if [ "$DRY" = 1 ]; then
  echo "DRY  plan: job $JOB, leg $LEG, mode $MODE; A (baseline) = $PKGA; B (candidate) = $PKGB"
  for x in $WARM; do n=${x%:*}; s=${x#*:}; echo "DRY  start $n side $s package $(pkg_of "$s") ($([ "$MODE" = rehB ] && echo "rehearsal of side B: one start, parsed, no trace rows" || echo "warm, not scored"))"; done
  for x in $PLAN; do n=${x%:*}; s=${x#*:}; echo "DRY  start $n side $s package $(pkg_of "$s")"; done
  if [ "$MODE" = probe ]; then
    echo "DRY  probe early-stop after start 3 (3:B): run kitab_score.py --phase probe3 on {1:A, 2:A, 3:B}; if correctness/integrity passes and 3B <= worst(1A,2A) on all decisive values -> VERDICT PROBE-EARLY-PASS (3 starts) exit 0; else continue 4:A..8:A"
  fi
  if [ "$MODE" = full ] || [ "$MODE" = probe ]; then for x in $REPEAT; do n=${x%:*}; s=${x#*:}; echo "DRY  second set start $n side $s package $(pkg_of "$s") (only when a value fails in the first set)"; done; fi
  if [ "$MODE" != reh ] && [ "$MODE" != rehB ]; then
    if [ -n "$LROW" ]; then
      echo "DRY  lock row: $LROW"
      echo "DRY  lock start FA side A package $PKGA ($([ "$MODE" = lock ] && echo "mode lock" || echo "only when the runs A differ: exit 11"))"
      echo "DRY  lock start FB side B package $PKGB (same)"
      echo "DRY  control start FA2 side A package $PKGA (only when FB differs from FA: exit 12)"
    else
      echo "DRY  no lock row for leg $LEG: a tip that does not repeat is a FAULT of the gate"
    fi
  fi
  echo "DRY  kit: a package that holds ds.model-facts.txt (the ONE loop) starts from a copy of the kit folder with the rows STRATA_ONE_MODEL=<package folder>/ds.model-facts.txt and STRATA_DS4_SLOT_KEEP=0 (kitab_legs.sh one_kit, and run_leg_bc); another package keeps the kit folder"
  echo "DRY  trace: the warm run W1 of side A sets DS4_READ_TRACE and DS4_READ_TRACE_OUT only when the binary of its package holds the name DS4_READ_TRACE_OUT (kitab_legs.sh trace_for); no other start sets them"
  echo "DRY  values of legs b and c: read_ms = the sum of prompt_ms of the measured requests (no factor, no condition; prompt_ms + predicted_ms of a request is not above 1.02 x (t1 - t0) of its client times, else NO DATA), ms_token = the sum of predicted_ms / the sum of the generated tokens, wall_ms = the sum of (t1 - t0) of the measured requests (the client times of u0ds_tee.py); a leg passes only if wall_ms passes too"
  echo "DRY  before each start: page cache drop (dd iflag=nocache, no root), card at or under 55 C, new slot folder, fresh frozen profile"
  echo "DRY  end: nothing ran"; exit 0
fi
RES=$HERE/res; R=$RES/$JOB
ENGINE_DIR=$HOME/.local/share/strata/install/engine-dsv41; REL=0.1.59-linux-x86_64-cuda-cuda13
STRATA_BIN=${KITAB_STRATA_BIN:-/data/apps/strata/terminal/0.1.59.1/bin/strata}
if [ "$LEG" = b ]; then
  TERM_SRV="$(dirname "$(dirname "$STRATA_BIN")")/serve/server.py"
  [ -f "$TERM_SRV" ] && [ "$(grep -c 'hold_due' "$TERM_SRV" 2>/dev/null || true)" -gt 0 ] || refuse "the terminal has no hold drain (6c3d862d)"
fi
SUITE=$HOME/bench/suite
for k in kit-smoke kit-smoke-t; do ( cd "$HERE/$k" && sha256sum -c --quiet KIT.sha256 ) > /dev/null 2>&1 || refuse "$k fails KIT.sha256"; done
for p in "$PKGA" "$PKGB"; do
  d=$ENGINE_DIR/$REL-$p
  [ -x "$d/strata-dsv41" ] || refuse "no package $d"
  ( cd "$d" && sha256sum -c --quiet DATA.sha256 ) > /dev/null 2>&1 || refuse "package $d fails DATA.sha256"
done
[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] || refuse "a card program runs"
env | grep -q -E '^(DS4_|STRATA_)' && refuse "a DS4_* or STRATA_* variable is set in the environment"
if [ "$MODE" = lock ]; then
  # the lock starts go into the existing folder of the job JOB: this kit, or the only other kit folder of the box that holds it
  [ -d "$R" ] || R=$(ls -d "$(dirname "$HERE")"/kitab-*/res/"$JOB" 2>/dev/null | head -2 | { read -r a; read -r b; [ -n "$a" ] && [ -z "$b" ] && echo "$a"; })
  [ -n "$R" ] && [ -f "$R/job.txt" ] || refuse "no single result folder of the job $JOB (the mode lock appends to an existing job)"
  grep -qx "leg $LEG" "$R/job.txt" && grep -qx "A $PKGA" "$R/job.txt" && grep -qx "B $PKGB" "$R/job.txt" || refuse "leg and packages differ from $R/job.txt"
  [ -e "$R/run-FA" ] || [ -e "$R/run-FB" ] || [ -e "$R/run-FA2" ] && refuse "a lock run exists in $R (no overwrite)"
  printf 'lock %s kit %s\n' "$(date +%F_%T)" "$HERE" >> "$R/job.txt"
else
  [ -e "$R" ] && refuse "result folder $R exists (no overwrite)"
  mkdir -p "$R"
  printf 'job %s\nleg %s\nmode %s\nA %s\nB %s\n' "$JOB" "$LEG" "$MODE" "$PKGA" "$PKGB" > "$R/job.txt"
fi
CH=$ENGINE_DIR/.chosen; CH0=$(cat "$CH")
SP=; EL=; MG=
cleanup() {
  [ -n "$SP" ] && kill "$SP" 2>/dev/null
  [ -n "$EL" ] && kill "$EL" 2>/dev/null
  [ -n "$MG" ] && kill "$MG" 2>/dev/null
  if pgrep -x strata-dsv41 > /dev/null; then STRATA_NO_HANDOVER=1 STRATA_COMPONENTS_DIR=/data/apps/strata/components-0.2.13 timeout 120 "$STRATA_BIN" launch --stop > /dev/null 2>&1; fi
  printf '%s\n' "$CH0" > "$CH"
  host-profile fans auto > /dev/null 2>&1
  say "package of record chosen again: $(cat "$CH"); fans auto"
}
trap cleanup EXIT
# CARD-KIT-RULES.md rule 1: maximum fans for the job, the EXIT trap restores auto; cooler_boost must read "on"
host-profile apply > /dev/null 2>&1 && host-profile fans max > /dev/null 2>&1
CB=$(tr -d '\r\n ' < /sys/devices/platform/msi-ec/cooler_boost 2>/dev/null)
echo "cooler_boost=$CB" > "$R/fans$([ "$MODE" = lock ] && echo -lock).txt"      # (the mode lock keeps the fans.txt of the job)
[ "$CB" = on ] || { say "cooler_boost is [$CB], not on"; echo "JOB VERDICT: NO DATA exit 4"; exit 4; }
guard_stop() { echo "$1" > "$R/GUARD"; STRATA_NO_HANDOVER=1 STRATA_COMPONENTS_DIR=/data/apps/strata/components-0.2.13 "$STRATA_BIN" launch --stop > /dev/null 2>&1 & sleep 10; pkill -TERM -x strata-dsv41; }
. "$SUITE/mem_guard.sh"
( mem_guard_watch "$JOB" guard_stop ) & MG=$!
. "$HERE/kitab_legs.sh"      # (again: the file that LEG.sha256 checked is the file in use)
# the directories whose files a run reads: their clean pages leave the page cache before each start
DROP_DIRS="/data/models/strata/models/deepseek-v4.1-flash-ISTA-DAS-Coder /data/models/strata/packs/deepseek-v4.1-flash-ista-das-coder /data/apps/build-dsv41/bench-cpulane/replay $ENGINE_DIR/$REL-$PKGA $ENGINE_DIR/$REL-$PKGB"
one_start() {   # one_start RUN SIDE
  local n=$1 s=$2 p d t w0 rc dn
  LOCKRUN=0; dn=run-$n$s; case "$n" in FA|FB|FA2) LOCKRUN=1; dn=run-$n ;; esac      # a lock start (run-FA, run-FB, run-FA2) takes the load and the sets of the lock row
  p=$(pkg_of "$s"); d=$R/$dn; mkdir "$d"
  python3 -I -B "$HERE/kitab_drop.py" $DROP_DIRS > "$d/drop.txt" 2>&1 || say "run $n: page cache drop fault: $(tail -1 "$d/drop.txt")"
  w0=$(date +%s)
  while :; do
    t=$(nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader,nounits | head -1 | tr -d ' ')
    [ "$t" -le 55 ] && break
    [ $(( $(date +%s) - w0 )) -ge 600 ] && break
    sleep 5
  done
  { echo "card_c $t waited_s $(( $(date +%s) - w0 ))"; grep -E '^(MemAvailable|Cached):' /proc/meminfo; grep Normal /proc/buddyinfo; } > "$d/start.txt"
  say "run $n side $s package $p | $(head -1 "$d/start.txt") | $(tail -1 "$d/drop.txt")"
  printf 'run %s\nside %s\npackage %s\nt0 %s\n' "$n" "$s" "$p" "$(date +%s.%N)" > "$d/meta.txt"
  rc=0
  TRACE=$(trace_for "$n" "$s" "$p")      # unit KIT-G4: the trace rows only for W1 of side A, and only when the binary has a reader (INT14-CARD-r0.md:85-87)
  [ "$n" = W1 ] && [ "$s" = A ] && [ "$TRACE" = 0 ] && say "run W1: the binary of package $p has no reader of DS4_READ_TRACE_OUT: the warm run keeps no read trace"
  run_leg "$LEG" "$p" "$d" "$n$s" || rc=$?
  printf 't1 %s\nrc %s\n' "$(date +%s.%N)" "$rc" >> "$d/meta.txt"
  printf '%s\n' "$CH0" > "$CH"
  if pgrep -x strata-dsv41 > /dev/null; then
    say "run $n: an engine still runs: stop"; STRATA_NO_HANDOVER=1 STRATA_COMPONENTS_DIR=/data/apps/strata/components-0.2.13 timeout 120 "$STRATA_BIN" launch --stop > /dev/null 2>&1; sleep 5
  fi
  [ -f "$R/GUARD" ] && { say "GUARDED: $(cat "$R/GUARD")"; echo "JOB VERDICT: NO DATA exit 4"; exit 4; }
  [ "$rc" = 3 ] && { tail -5 "$d/leg.log" 2>/dev/null | cut -c1-300; refuse "terminal is not the hold copy"; }
  [ "$rc" = 0 ] || { say "run $n: the leg ended with rc $rc"; tail -5 "$d/leg.log" 2>/dev/null | cut -c1-300; echo "JOB VERDICT: NO DATA exit 4"; exit 4; }
  python3 -I -B "$HERE/kitab_score.py" "$R" --leg "$LEG" --run "$dn" || { echo "JOB VERDICT: NO DATA exit 4"; exit 4; }
}
T0=$(date +%s)
KITAB_TAINT_RETRY=${KITAB_TAINT_RETRY:-2}
MIN_BUSY_SAMPLES=11
cls() { python3 -I -B -c 'import json,sys; print(json.load(open(sys.argv[1]))["report"].get("leg_class"))' "$R/run-$1/run.json"; }
busy_of() { python3 -I -B -c 'import json,sys; print(json.load(open(sys.argv[1]))["report"].get("busy_samples") or 0)' "$R/run-$1/run.json"; }
valid_start() {
  local n=$1 s=$2 dn=$1$2 try=0 c b
  while :; do
    one_start "$n" "$s"
    c=$(cls "$dn"); b=$(busy_of "$dn")
    if [ "$c" = N ] && [ "${b:-0}" -ge "$MIN_BUSY_SAMPLES" ]; then
      return 0
    fi
    try=$((try + 1))
    [ "$try" -le "$KITAB_TAINT_RETRY" ] || { say "run $dn: still invalid after $KITAB_TAINT_RETRY retries (class $c, busy $b); leaving for scorer NO DATA"; return 0; }
    say "run $dn: class $c (busy $b) invalid under CARD-KIT-RULES -> archiving to run-$dn.taint-$try and re-running after cool-down"
    mv "$R/run-$dn" "$R/run-$dn.taint-$try"
  done
}
score_lock() {   # score_lock PHASE: score; exit 11 (NEED_LOCK) = the lock starts FA and FB; exit 12 (NEED_LOCK_CTRL) = FA2; then score again. Sets V.
  local c
  while :; do
    python3 -I -B "$HERE/kitab_score.py" "$R" --leg "$LEG" --phase "$1"; c=$?
    case $c in
      11) { [ -e "$R/run-FA" ] || [ -e "$R/run-FB" ]; } && return 4
          say "the runs A differ: the lock pair FA (package A) and FB (package B)"; one_start FA A; one_start FB B ;;
      12) [ -e "$R/run-FA2" ] && return 4
          say "FB differs from FA: the control start FA2 (package A)"; one_start FA2 A ;;
      *) return $c ;;
    esac
  done
}
if [ "$MODE" = lock ]; then
  # the runs of the job were parsed by the scorer of their kit: parse them again (run.json of an older scorer is refused by the phase)
  for d in "$R"/run-*; do case "$d" in *.taint-*) continue ;; esac; python3 -I -B "$HERE/kitab_score.py" "$R" --leg "$LEG" --run "$(basename "$d")" > /dev/null || say "$(basename "$d"): parse rc $?"; done
  PH=first; [ -d "$R/run-9A" ] && PH=final
  score_lock "$PH"; V=$?
else
  for x in $WARM; do one_start "${x%:*}" "${x#*:}"; done
  if [ "$MODE" = full ] || [ "$MODE" = probe ]; then
    C1=$(cls W1A); C2=$(cls W2A)
    if [ "$C1" != "$C2" ] || { [ "$C2" != N ] && [ "$C2" != T ]; }; then say "warm runs hold class $C1 then $C2: one more warm run"; one_start W3 A; say "warm run W3 holds class $(cls W3A)"; fi
  fi
  early_stopped=0
  for x in $PLAN; do
    valid_start "${x%:*}" "${x#*:}"
    if [ "$MODE" = probe ] && [ "$x" = "3:B" ]; then
      score_lock probe3; V=$?
      if [ "$V" = 0 ]; then
        say "probe early-stop after 3:B: 3B <= worst(1A,2A) on all decisive values"
        early_stopped=1
        break
      elif [ "$V" = 13 ]; then
        say "probe continue after 3:B: 3B > worst(1A,2A) on at least one decisive value; running remaining starts"
      else
        say "probe stopped after 3:B with rc $V"
        early_stopped=1
        break
      fi
    fi
  done
  if [ "$MODE" = reh ] || [ "$MODE" = rehB ]; then
    say "rehearsal done after $(( $(date +%s) - T0 )) s"
    echo "JOB VERDICT: PASS exit 0 (rehearsal: one run parsed)"; exit 0
  fi
  if [ "$early_stopped" = 0 ]; then
    score_lock first; V=$?
    if [ "$V" = 10 ]; then
      say "a value fails in the first set: the second set of 8 runs"
      for x in $REPEAT; do valid_start "${x%:*}" "${x#*:}"; done
      score_lock final; V=$?
    fi
  fi
fi
say "job done after $(( $(date +%s) - T0 )) s"
if [ "$MODE" = probe ] && [ "${early_stopped:-0}" = 1 ] && [ "$V" = 0 ]; then
  echo "VERDICT PROBE-EARLY-PASS (3 starts: 3B <= worst(1A,2A) on all decisive values)"
  echo "JOB VERDICT: PROBE-EARLY-PASS exit 0"
  exit 0
fi
case $V in 0) W=PASS ;; 1) W=FAIL ;; 2) W=FAULT ;; 10) W=REPEAT ;; *) W="NO DATA"; V=4 ;; esac
echo "JOB VERDICT: $W exit $V"
exit $V
