# joblib.sh - the shared job library, first form (29 Nov 2026, desk\inkling2\EXIT\joblib). ASD-STE100. Bash; a job sources it:
#   JL_DIR=/data/apps/inkling2/joblib; . "$JL_DIR/joblib.sh"
# Mo, 29 Nov 12:28: "Implement it" (FABLE-COMPLETION-PLAN.md C2; decision D7). RWR R1 + R3: the job only measures; the one scorer
# (score.py, beside this file) gives each speed verdict; this file holds the job method that 22 job scripts held as hand copies.
# The job keeps its data only: legs, sides, sets, pins, tags. Model, paths and PC are data (variables below), not code.
#
# Each function names the job lines that it replaces (the 22 hand copies of 29 Nov, `grep -rl NULL_m wf29-*`; the box S789 copies).
#   jl_refuse     REFUSED + exit 3 (dry: a NOTE line, the run goes on)  ink_b138_uqk_r2.sh:255 stop(); ink_s789_conf.sh:71 fail()
#   jl_env_clean  no INK_* in the job environment                      ink_b138_uqk_r2.sh:262-265; ink_s789_conf.sh:301-302
#   jl_need_set   set file version, PKG, the canonical switch list     ink_b138_uqk_r2.sh:267-279; REBASE-V16-CHECKLIST.md items 1, 4
#   jl_out        the result folder and the record files               ink_s789_conf.sh:70; ink_b138_uqk_r2.sh:318
#   jl_fans_max   host-profile apply + fans max; cooler_boost record   ink_b138_uqk_r2.sh:321-323; ink_s789_conf.sh:311; checklist 17
#   jl_trap       the EXIT trap: samplers off, engine stop, fans auto  ink_b138_uqk_r2.sh:319-320; ink_s789_conf.sh:310; ink_s789_soak.sh:294
#   jl_engine_stop TERM, wait, KILL, each with a logged reason          ink_s789_conf.sh:75 / ink_s789_soak.sh:85 / ink_b138_uqk_r2.sh:257
#                 (stop_engine with no log line); the driver form with QUIT + stdin EOF is joblib.py Engine.stop (ink_replay.py:241-262;
#                 ink_b136_swapdr_r3.sh:705-720 and its atexit :662-667)
#   jl_leg        one leg under a measured timeout; legs.tsv row        ink_s789_conf.sh:187-203 rp_leg; ink_b138_uqk_r2.sh:352-366 leg()
#   jl_lever_result + jl_sr19  SR 19: stop the job when the last 2 lever legs failed or a class H leg came (spec item 9; RWR R3)
#                 ink_b138_uqk_r2.sh:360-365 (class H only); the 55 card minutes of ink-b113skva-2 (STANDING-RULES.md:20)
#   jl_row        a check row of the job (fault | lever | nodata | info) gate-row text of each job (row() in b138 :489, b142 :462-470)
#   jl_taint      the taint read of timed-intruders.jsonl               hand reads of TR:148; qadd.py side_busy:779-818 (the row form)
#   jl_finish     score.py --verdict, then the cleanup, then ONE last line "JOB VERDICT: <word> exit <n>"; exit n
#                 ink_b138_uqk_r2.sh:640-655; B1-CLOCK-FIX-BRIEF.md item 4 (0 PASS, 1 FAIL, 4 NO DATA, 5 fault, 3 refused);
#                 a scorer crash = 5 (brief, REDACTED 07:3x; ink_b144_macro.sh:133-140)
#   jl_rehearse_end  the rehearsal record (RWR R2): leg times by kind; timeouts = 1.5 x the times; read by prestage_check line 1 and 4
# The crash row (rc -11 / -6 in a lever leg = FAIL 1; -9 = fault 5), the leg gate, the E2-active check and the speed rule are in score.py
# (one copy); the job prints their check lines through joblib.py, which loads score.py.
# Not in this file: the anchor form and the stage steps (stage_job.sh); the pre-stage check (job_lint.py prestage).

JL_VERSION=1
JL_DIR=${JL_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}
JL_PYTHON=${JL_PYTHON:-python3}
JL_HOSTPROFILE=${JL_HOSTPROFILE:-host-profile}                       # the box tool (Mo's allowed tweak: fans at max during jobs)
JL_CONF=${JL_CONF:-$JL_DIR/lib.conf.json}                            # data: engine process name, env prefixes, dry variable, set row prefixes (no name in this code)
JL_CALIB=${JL_CALIB:-$JL_DIR/calib_probes.json}                      # data: the free-box band (precondition) and the power readers (WP14)
jl_conf() { "$JL_PYTHON" -I -c 'import json,sys; v=json.load(open(sys.argv[1]))[sys.argv[2]]; print(" ".join(v) if isinstance(v,list) else v)' "$JL_CONF" "$1" 2> /dev/null; }
jl_reader() { "$JL_PYTHON" -I -c 'import json,sys; print(json.load(open(sys.argv[1]))["power_readers"][sys.argv[2]])' "$JL_CALIB" "$1" 2> /dev/null; }   # one_calib.py reader NAME
JL_COOLER=${JL_COOLER:-$(jl_reader cooler_boost)}                    # checklist item 17; the path is data (calib_probes.json power_readers)
[ -n "$JL_COOLER" ] || { JL_COOLER=/dev/null; echo "NOVERDICT: no cooler_boost reader in $JL_CALIB (power_readers): the fans record is unreadable" >&2; }
JL_ENGINE=${JL_ENGINE:-$(jl_conf engine_proc)}                       # the engine process name (pkill -x, never -f: job_lint K1); data: lib.conf.json
JL_QD=${JL_QD:-$HOME/bench}
JL_INTRUDERS=${JL_INTRUDERS:-$JL_QD/timed-intruders.jsonl}
JL_TERM_S=${JL_TERM_S:-30}                                           # ink_replay.py stop_name: TERM, 30 s, then KILL
JL_SR19_N=${JL_SR19_N:-2}                                            # RWR R3: 2 failed lever legs in a row = stop
JL_REHEARSE=${JL_REHEARSE:-0}
JL_LEVER_FAILS=0; JL_ON_EXIT=""; JL_FAMILY=${JL_FAMILY:-}; JL_FINISHED=0

jl_py() { "$JL_PYTHON" -I -B "$JL_DIR/joblib.py" "$@"; }

jl_refuse() {   # jl_refuse TEXT: before any leg; exit 3 (dry: a NOTE line only, so a dry run shows every refusal)
  if [ "${DRY:-0}" = 1 ]; then echo "DRY  NOTE (stops on the box with exit 3): $*"; return 0; fi
  JL_FINISHED=1; echo "REFUSED: $*"; echo "JOB VERDICT: REFUSED ($*) exit 3"; exit 3
}

jl_cpu_idle() {   # jl_cpu_idle: prints the CPU idle fraction (idle + iowait over all jiffies) over JL_IDLE_S seconds (default 2) from the "cpu " line of /proc/stat; rc 1 = not readable. An INSTANT value: the 1-minute load average stays above 1.0 for about 3 min after an engine job (box facts 23:36).
  # Test hook: JL_IDLE_SAMPLES="FILE1 FILE2" reads the two samples from files (no wait).
  local f1 f2 a b
  if [ -n "${JL_IDLE_SAMPLES:-}" ]; then f1=${JL_IDLE_SAMPLES% *}; f2=${JL_IDLE_SAMPLES#* }
    a=$(grep -m1 '^cpu ' "$f1" 2> /dev/null); b=$(grep -m1 '^cpu ' "$f2" 2> /dev/null)
  else f1=${JL_STAT:-/proc/stat}; a=$(grep -m1 '^cpu ' "$f1" 2> /dev/null); sleep "${JL_IDLE_S:-2}"; b=$(grep -m1 '^cpu ' "$f1" 2> /dev/null); fi
  [ -n "$a" ] && [ -n "$b" ] || return 1
  awk -v a="$a" -v b="$b" 'BEGIN{n=split(a,x," "); m=split(b,y," "); if (n < 6 || m < 6) exit 1; ta=0; tb=0; for(i=2;i<=n;i++) if (i <= 9) ta+=x[i]; for(i=2;i<=m;i++) if (i <= 9) tb+=y[i]
    dt=tb-ta; di=(y[5]+y[6])-(x[5]+x[6]); if (dt <= 0) exit 1; printf "%.4f\n", di/dt}'
}

jl_preflight_end() {   # jl_preflight_end: the PREFLIGHT mode (qadd.py G11 step 4, architect section 17.3): JL_PREFLIGHT=1 runs the refusals of G0 for real (the tools, the pins, the sets, the binaries, set -u) at queue time;
  # the state checks (box free, RAM, power state) are skipped, they are the state of the run time. No leg runs: the script ends here with rc 0 and the line PREFLIGHT OK.
  [ "${JL_PREFLIGHT:-0}" = 1 ] || return 0
  JL_FINISHED=1; echo "PREFLIGHT OK: the refusals of G0 of $JOB passed; no leg ran"; exit 0
}

jl_box_free() {   # jl_box_free: the box is free (Mo rule: a loaded box gives wrong values). The band is DATA: calib_probes.json "precondition" (max_load1, min_avail_frac); no literal here.
  # 1-minute load below max_load1; MemAvailable / MemTotal at or above min_avail_frac; no engine process; the card free. rc 1 = not free; rc 2 = no band or no engine name (NOVERDICT).
  [ "${JL_PREFLIGHT:-0}" = 1 ] && return 0      # the state of the run time, not of the queue time
  local band ml mf mi ld av tot idle
  band=$("$JL_PYTHON" -I -c 'import json,sys; p=json.load(open(sys.argv[1]))["precondition"]; print(float(p["max_load1"]), float(p["min_avail_frac"]), float(p["min_cpu_idle_frac"]))' "$JL_CALIB" 2> /dev/null) || { echo "box not free: NOVERDICT no precondition band in $JL_CALIB"; return 2; }
  read -r ml mf mi <<< "$band"
  [ -n "$JL_ENGINE" ] || { echo "box not free: NOVERDICT no engine name (engine_proc of $JL_CONF)"; return 2; }
  # the INSTANT check first: CPU idle over 2 s at or above min_cpu_idle_frac. The load average (1 minute) is the second signal: it decides only when the instant value is not readable.
  idle=$(jl_cpu_idle 2> /dev/null)
  if [ -n "$idle" ]; then
    awk -v a="$idle" -v b="$mi" 'BEGIN{exit !(a >= b)}' || { echo "box not free: CPU idle $idle over ${JL_IDLE_S:-2} s is under min_cpu_idle_frac $mi (of $JL_CALIB)"; return 1; }
  else
    ld=$(cut -d" " -f1 "${JL_LOADAVG:-/proc/loadavg}" 2> /dev/null)
    awk -v a="${ld:-99}" -v b="$ml" 'BEGIN{exit !(a < b)}' || { echo "box not free: load $ld >= $ml (max_load1 of $JL_CALIB; /proc/stat not readable)"; return 1; }
  fi
  av=$(awk '/^MemAvailable:/ {print $2}' "${JL_MEMINFO:-/proc/meminfo}" 2> /dev/null); tot=$(awk '/^MemTotal:/ {print $2}' "${JL_MEMINFO:-/proc/meminfo}" 2> /dev/null)
  awk -v a="${av:-0}" -v t="${tot:-0}" -v f="$mf" 'BEGIN{exit !(t > 0 && a / t >= f)}' || { echo "box not free: MemAvailable $av of MemTotal $tot kB is under min_avail_frac $mf (of $JL_CALIB)"; return 1; }
  ! pgrep -x "$JL_ENGINE" > /dev/null || { echo "box not free: engine $JL_ENGINE runs"; return 1; }
  jl_card_free || { echo "box not free: the card has a compute process"; return 1; }
}

jl_env_clean() {
  jl_pairlane_env_refuse   # no INK_* switch in the job environment (the legs set their own); INK_DRY is the dry variable of qadd G11
  local x="" p dv; dv=$(jl_conf dry_var)
  for p in $(jl_conf env_prefixes); do x="$x$(env | grep -E "^$p" | grep -v "^$dv=" | cut -d= -f1 | tr '\n' ' ')"; done
  [ -z "$x" ] || jl_refuse "engine switches ($(jl_conf env_prefixes)) are set in the job environment (only $dv is allowed): $x"
  [ -z "${SEALED_OK:-}" ] || jl_refuse "SEALED_OK is set in the job environment (only the sealed legs set it)"
}

jl_canon() { printf '%s\n' "$1" | tr ',' '\n' | tr -d '\r' | sed '/^$/d' | LC_ALL=C sort | paste -sd, -; }

jl_need_set() {   # jl_need_set SET_FILE EXP_VER EXP_PKG CANON_LIST -> JL_SET_SW (comma list), JL_SET_VER, JL_SET_PKG, JL_SET_SHA16, JL_SET_N
  local f=$1
  [ -r "$f" ] || { jl_refuse "set file $f is not readable"; return 0; }
  JL_SET_PKG=$(sed -n 's/^PKG=//p' "$f" | tr -d '\r' | head -1)
  JL_SET_VER=$(awk -F= '/^ADOPTED_SET_VERSION=/{gsub(/\r/,"",$2); print $2; exit}' "$f")
  JL_SET_SW=$(grep -E "^${JL_SET_RX:-($(jl_conf set_row_prefixes | tr " " "|"))}_[A-Z0-9_]+=" "$f" | tr -d ' \r' | paste -sd, -)
  JL_SET_SHA16=$(sha256sum < "$f" | cut -c1-16)
  JL_SET_N=$(printf '%s' "$JL_SET_SW" | tr ',' '\n' | grep -c . || true)
  [ "$JL_SET_VER" = "$2" ] || jl_refuse "set file version is '${JL_SET_VER:-empty}'; this job needs ADOPTED_SET_VERSION=$2"
  [ "$JL_SET_PKG" = "$3" ] || jl_refuse "set file PKG is '${JL_SET_PKG:-empty}', not $3"
  [ "$(jl_canon "$JL_SET_SW")" = "$(jl_canon "$4")" ] || jl_refuse "set file switches are not the canonical list of the job ($JL_SET_N switches)"
}

jl_out() {   # jl_out RESULTS_DIR JOB -> OUT (made), the record files
  OUT=$1/$2/$2-$(date +%Y%m%d-%H%M%S)
  mkdir -p "$OUT" || { echo "REFUSED: cannot make $OUT"; exit 3; }
  printf '# label\tstart_epoch\tend_epoch\tseconds\trc\tkind\n' > "$OUT/legs.tsv"
  printf '# name\tclass\tword\ttext\n' > "$OUT/rows.tsv"
  : > "$OUT/engine-stops.txt"
  [ -z "${JL_PRE_ROWS:-}" ] || printf '%s' "$JL_PRE_ROWS" >> "$OUT/rows.tsv"      # the rows of the refusals before this call (G0 had no OUT)
  JL_PRE_ROWS=""
  export OUT
}

jl_row() {   # jl_row NAME CLASS WORD TEXT; CLASS fault (5) | lever (1) | nodata (4) | info (0); the scorer reads OUT/rows.tsv
  # Before jl_out there is no OUT (set -u: "OUT: unbound variable", box fault of the lib 0a415e7e, tonight): the row goes to JL_PRE_ROWS and jl_out writes it.
  local line; line=$(printf '%s\t%s\t%s\t%s\n' "$1" "$2" "$3" "$(printf '%s' "$4" | tr '\t\n' '  ')")
  if [ -n "${OUT:-}" ]; then printf '%s\n' "$line" >> "$OUT/rows.tsv"; else JL_PRE_ROWS="${JL_PRE_ROWS:-}$line"$'\n'; fi
  echo "ROW $1: $3 ($2): $4"
}

jl_fans_max() {   # checklist item 17: host-profile apply; fans max; the cooler_boost state at start is the record (not "on" = NO DATA)
  "$JL_HOSTPROFILE" apply > /dev/null 2>&1; "$JL_HOSTPROFILE" fans max > /dev/null 2>&1
  local fb; fb=$(cat "$JL_COOLER" 2> /dev/null | tr -d '\r\n ')
  echo "${fb:-unreadable}" > "$OUT/fans.txt"
  echo "fans: cooler_boost=${fb:-unreadable} (checklist item 17: must be on; not on = the speed and record rows are NO DATA)"
}

jl_engine_stop() {   # jl_engine_stop REASON: TERM, wait JL_TERM_S, then KILL; each step with its reason in OUT/engine-stops.txt
  local pids i
  pids=$(pgrep -x "$JL_ENGINE" | tr '\n' ' ')
  [ -n "$pids" ] || return 0
  echo "$(date +%T) ENGINE STOP ($1): TERM $JL_ENGINE pid $pids" | tee -a "${OUT:-/tmp}/engine-stops.txt"
  pkill -TERM -x "$JL_ENGINE" 2> /dev/null
  for i in $(seq 1 "$JL_TERM_S"); do pgrep -x "$JL_ENGINE" > /dev/null || { echo "$(date +%T) ENGINE STOP ($1): ended on TERM after ${i} s" >> "${OUT:-/tmp}/engine-stops.txt"; return 0; }; sleep 1; done
  echo "$(date +%T) ENGINE STOP ($1): no end on TERM in ${JL_TERM_S} s: KILL pid $(pgrep -x "$JL_ENGINE" | tr '\n' ' ')" | tee -a "${OUT:-/tmp}/engine-stops.txt"
  pkill -KILL -x "$JL_ENGINE" 2> /dev/null; sleep 3
  return 1
}

jl_engine_up() { pgrep -x "$JL_ENGINE" > /dev/null; }       # the engine process runs (pgrep -x over the data name; rule 20 a: no engine name in a job script)
jl_engine_term() { pkill -TERM -x "$JL_ENGINE"; }           # TERM the engine process (the K14 guard stop of a job; jl_engine_stop does TERM, wait, KILL)

jl_cleanup() {   # the EXIT trap: the hooks of the job (samplers off), the engine stop, fans auto
  local h
  for h in $JL_ON_EXIT; do "$h" 2> /dev/null; done
  jl_engine_stop "job end ($JOB)"
  "$JL_HOSTPROFILE" fans auto > /dev/null 2>&1
  echo "$(date +%T) $JOB: engine stopped, fans auto"
}

jl_trap() { trap 'jl_cleanup; [ "$JL_FINISHED" = 1 ] || echo "JOB VERDICT: NO VERDICT (fault: the job ended before jl_finish; not a lever result, rule 18) exit 5"' EXIT; }

jl_leg() {   # jl_leg LABEL KIND TIMEOUT_S CMD...; KIND lever (a B side) | anchor | other. Output goes where the caller sends it.
  local lab=$1 kind=$2 tmo=$3 t0 t1 rc; shift 3
  if [ "${DRY:-0}" = 1 ]; then echo "DRY  leg $lab ($kind, timeout ${tmo} s): $(printf '%q ' "$@" | cut -c1-260)"; return 0; fi
  t0=$(date +%s.%N)
  timeout -k 30 "$tmo" "$@"; rc=$?
  t1=$(date +%s.%N)
  jl_engine_stop "after leg $lab, rc $rc" > /dev/null
  printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$lab" "$t0" "$t1" "$(awk -v a="$t0" -v b="$t1" 'BEGIN{printf "%.1f", b - a}')" "$rc" "$kind" >> "$OUT/legs.tsv"
  case "$rc" in
    124|137) jl_row "timeout $lab" fault "NO VERDICT" "leg $lab ran into its timeout of $tmo s (rc $rc; a timeout from the rehearsal x 1.5, RWR R2)" > /dev/null
             jl_leg_orphans "$lab" "${t0%.*}" ;;
  esac
  return "$rc"
}

jl_leg_orphans() {   # jl_leg_orphans LABEL T0_EPOCH: after a leg timeout (rc 124 or 137) stop the engine of that leg by its PID, then wait until the card is free (J5 1203: the next leg failed with "the card is in use")
  # The PIDs: each compute process of the card (JL_CARD_TOOL) and each process named JL_ENGINE. A PID with a start time before T0 is not of this leg: it stays and is logged.
  local p pids i st f=${OUT:-/tmp}/engine-stops.txt
  pids=$( { ${JL_CARD_TOOL:-nvidia-smi} --query-compute-apps=pid --format=csv,noheader 2> /dev/null | tr -d ' \r'; pgrep -x "$JL_ENGINE"; } | grep -E '^[0-9]+$' | sort -un | tr '\n' ' ')
  for p in $pids; do
    [ -d "/proc/$p" ] || continue
    st=$(stat -c %Y "/proc/$p" 2> /dev/null || echo 0)
    if [ "$st" -lt "$2" ]; then echo "$(date +%T) LEG TIMEOUT ($1): pid $p started before the leg: not stopped" >> "$f"; continue; fi
    echo "$(date +%T) LEG TIMEOUT ($1): TERM pid $p ($(head -c 30 "/proc/$p/comm" 2> /dev/null | tr -d '\n'))" | tee -a "$f"
    kill -TERM "$p" 2> /dev/null
    for i in $(seq 1 "$JL_TERM_S"); do [ -d "/proc/$p" ] || break; sleep 1; done
    if [ -d "/proc/$p" ]; then echo "$(date +%T) LEG TIMEOUT ($1): no end on TERM in ${JL_TERM_S} s: KILL pid $p" | tee -a "$f"; kill -KILL "$p" 2> /dev/null; sleep 3; fi
  done
  if jl_card_free; then echo "$(date +%T) LEG TIMEOUT ($1): the card is free" >> "$f"
  else echo "$(date +%T) LEG TIMEOUT ($1): the card is NOT free after the stop" | tee -a "$f"; jl_row "card after timeout $1" fault "NO VERDICT" "the card has a compute process after the stop of the timed out leg $1 (engine-stops.txt): the next leg would fail" > /dev/null; fi
  return 0
}

jl_lever_result() {   # jl_lever_result LABEL OK(0|1): the SR 19 count of failed lever legs in a row
  if [ "$2" = 0 ]; then JL_LEVER_FAILS=0; else JL_LEVER_FAILS=$((JL_LEVER_FAILS + 1)); fi
  jl_sr19 "$1"
}

jl_sr19() {   # SR 19: stop at once when the job can no longer decide; the scorer still gives the verdict of the records
  local why="" cd
  [ "$JL_LEVER_FAILS" -ge "$JL_SR19_N" ] && why="the last $JL_LEVER_FAILS lever legs failed (up to $1)"
  if [ -z "$why" ]; then
    cd=$("$JL_PYTHON" -I -B "$JL_DIR/score.py" "$OUT" --can-decide 2>&1); [ $? = 4 ] && why=$(echo "$cd" | tail -1)
  fi
  [ -n "$why" ] || return 0
  jl_row sr19 nodata "STOPPED" "SR 19: $why; the job stops (STANDING-RULES.md:20; RWR R3)"
  jl_finish
}

jl_taint() {   # the rows of this job in the timed watch (kind intruder) -> OUT/taint.jsonl; the scorer prints them, it never judges by them
  jl_py taint "$OUT" "$JOB" "$JL_INTRUDERS" 2>&1 | tail -1
}

jl_exit_word() { case "$1" in 0) echo PASS ;; 1) echo FAIL ;; 3) echo REFUSED ;; 4) echo "NO DATA" ;; *) echo "NO VERDICT" ;; esac; }

jl_finish() {   # the one scorer gives the verdict; cleanup first; the JOB VERDICT line is the last line; exit = its code
  local rc vl
  JL_FINISHED=1
  jl_taint
  [ "$JL_REHEARSE" = 1 ] && jl_rehearse_end
  "$JL_PYTHON" -I -B "$JL_DIR/score.py" "$OUT" --verdict ${JL_FAMILY:+--family "$JL_FAMILY"} > "$OUT/verdict.txt" 2>&1; rc=$?
  case "$rc" in 0|1|4|5) ;; *) echo "JOB VERDICT: NO VERDICT (fault: score.py rc $rc; not a lever result, rule 18) exit 5" >> "$OUT/verdict.txt"; rc=5 ;; esac
  grep -v '^JOB VERDICT' "$OUT/verdict.txt"
  vl=$(grep '^JOB VERDICT' "$OUT/verdict.txt" | tail -1)
  [ -n "$vl" ] || { vl="JOB VERDICT: NO VERDICT (fault: no verdict line from score.py) exit 5"; rc=5; }   # a crash before the hook (rc 1, no line) = 5
  ( cd "$OUT" && find . -type f ! -name 'MANIFEST.sha256*' -print0 | sort -z | xargs -0 sha256sum > MANIFEST.sha256.part && mv MANIFEST.sha256.part MANIFEST.sha256 )
  trap - EXIT; jl_cleanup
  echo "$vl"
  exit "$rc"
}

jl_lib_pin() {   # jl_lib_pin SHA16: the library pin of the job (an argument of its fields line, RWR R3): JOBLIB.SHA256 and every file in it
  local got; got=$(sha256sum < "$JL_DIR/JOBLIB.SHA256" 2> /dev/null | cut -c1-16)
  [ "$got" = "$1" ] || { jl_refuse "the job library pin is ${1:-empty}, $JL_DIR/JOBLIB.SHA256 is ${got:-missing}"; return 0; }
  ( cd "$JL_DIR" && sha256sum -c --quiet JOBLIB.SHA256 > /dev/null 2>&1 ) || jl_refuse "a file of the job library differs from JOBLIB.SHA256 ($JL_DIR)"
  echo "job library: $JL_DIR, JOBLIB.SHA256 sha16 $got, files checked"
}

jl_pin() {   # jl_pin FILE SHA256: a pinned file (pins come from pingen, nobody types a pin); ink_s789_conf.sh:293
  [ -f "$1" ] && [ "$(sha256sum < "$1" | cut -c1-64)" = "$2" ] || jl_refuse "$1 is not the pinned file (${2:0:16})"
}

jl_card_free() {   # the card has no compute process within 120 s (ink_s789_conf.sh:74)
  local i; for i in $(seq 1 "${JL_CARD_TRIES:-60}"); do [ -z "$(${JL_CARD_TOOL:-nvidia-smi} --query-compute-apps=pid --format=csv,noheader 2> /dev/null)" ] && return 0; sleep 2; done; return 1
}

jl_memav() { awk '/^MemAvailable:/ {print $2}' "${JL_MEMINFO:-/proc/meminfo}"; }
jl_ram_floor_kb() { jl_conf min_avail_kb; }   # the job floor of MemAvailable in kB: DATA (lib.conf.json min_avail_kb); no literal in a job script (rule 20 a; WP13 W7)
jl_ram_ok() {   # jl_ram_ok: MemAvailable at or above the floor of the data file. rc 1 = under the floor; rc 2 = no floor in the data (NOVERDICT)
  [ "${JL_PREFLIGHT:-0}" = 1 ] && return 0
  local f; f=$(jl_ram_floor_kb); [ -n "$f" ] || { echo "NOVERDICT: no min_avail_kb in $JL_CONF"; return 2; }
  [ "$(jl_memav)" -ge "$f" ]
}

JL_G=; JL_MW=; JL_RW=
jl_memguard_on() {   # the box mem_guard watch (suite/mem_guard.sh: mem_guard_watch); a guard stop writes OUT/guard.log (ink_s789_conf.sh:77-79)
  jl_guard_stop() { echo "$(date +%T) mem_guard stop" >> "$OUT/guard.log"; jl_engine_term; sleep 20; }
  if ! declare -F mem_guard_watch > /dev/null; then      # N2d (F2, 30 Nov): the function is in the box file suite/mem_guard.sh; the job scripts of one/ do not source it
    local mg=${JL_MEM_GUARD:-$HOME/bench/suite/mem_guard.sh}
    [ -r "$mg" ] && . "$mg"
  fi
  if ! declare -F mem_guard_watch > /dev/null; then
    jl_row "mem guard" fault "NO VERDICT" "mem_guard_watch is not defined (no ${JL_MEM_GUARD:-$HOME/bench/suite/mem_guard.sh}): the legs run WITHOUT the memory guard"
    return 0
  fi
  ( while mem_guard_watch "$JOB" jl_guard_stop; [ $? = 3 ]; do :; done ) & JL_G=$!
}
jl_memguard_off() { [ -n "$JL_G" ] && { kill "$JL_G" 2> /dev/null; wait "$JL_G" 2> /dev/null; }; JL_G=; }
jl_memav_on() {   # jl_memav_on FILE plain|stamped: MemAvailable at 1 Hz (ink_s789_conf.sh:82, ink_s789_soak.sh:94)
  if [ "$2" = stamped ]; then ( while :; do echo "$(date +%s) $(jl_memav)"; sleep 1; done ) > "$1" 2> /dev/null & JL_MW=$!
  else ( while :; do jl_memav; sleep 1; done ) > "$1" 2> /dev/null & JL_MW=$!; fi
}
jl_memav_off() { [ -n "$JL_MW" ] && { kill "$JL_MW" 2> /dev/null; wait "$JL_MW" 2> /dev/null; }; JL_MW=; }
jl_rss_on() {   # jl_rss_on FILE: "epoch pid rss_kB" each 10 s (ink_s789_soak.sh:92)
  ( while sleep 10; do p=$(pgrep -x "$JL_ENGINE" | head -1); [ -n "$p" ] && echo "$(date +%s) $p $(ps -o rss= -p "$p" | tr -d ' ')"; done ) > "$1" 2> /dev/null & JL_RW=$!
}
jl_rss_off() { [ -n "$JL_RW" ] && { kill "$JL_RW" 2> /dev/null; wait "$JL_RW" 2> /dev/null; }; JL_RW=; }
jl_samplers_off() { jl_memguard_off; jl_memav_off; jl_rss_off; }
JL_ON_EXIT="jl_samplers_off"

jl_tmo() {   # jl_tmo KIND DEFAULT_S: the leg timeout = max(DEFAULT, the rehearsal value JL_TMO_<KIND> of timeouts.env beside the job)
  local v; v=$(eval "echo \${JL_TMO_$1:-0}")
  [ "${v:-0}" -gt "$2" ] 2> /dev/null && echo "$v" || echo "$2"
}

jl_rehearse_end() {   # RWR R2: the rehearsal record OUT/rehearse.json (leg times by kind; timeouts = factor x times; tar and binary sha)
  jl_py rehearse-record "$OUT" "$(jl_tar_sha)" "${JL_BIN_SHA:-unset}" "${JL_KINDS:-}" 2>&1 | tail -2
}

jl_tar_sha() {   # the sha256 of the stage tar: JL_TAR_SHA (env), else the file of the tar JL_TAR, else JL_DIR/stage-tar.JOB.sha256 (stage_job.sh writes one file for each job name: a second stage call cannot change it); "unset" if none
  local s=${JL_TAR_SHA:-}
  [ -z "$s" ] && [ -n "${JL_TAR:-}" ] && [ -f "$JL_TAR" ] && s=$(sha256sum < "$JL_TAR" | cut -c1-64)
  [ -z "$s" ] && [ -n "${JOB:-}" ] && [ -r "$JL_DIR/stage-tar.$JOB.sha256" ] && s=$(tr -d " \r\n" < "$JL_DIR/stage-tar.$JOB.sha256")
  case "$s" in *[!0-9a-f]* | "") s=unset ;; esac
  [ "${#s}" = 64 ] || s=unset
  echo "$s"
}

jl_pc_state() {   # jl_pc_state PCFILE LABEL: the power rows "power.<name> <value>" of the PC file against the box state, before a leg (A7, function 10)
  # rows: power.cooler_boost (file JL_COOLER), power.cpu_governor (cpu0 scaling_governor, JL_GOV), power.gpu_clock_lock (nvidia-smi clocks.max.sm: "none" or a number, JL_NVSMI)
  # return 0 = every row equal; 1 = a row differs (the leg value is NO DATA, not a loss: jl_row nodata); 2 = no power row or a state not readable (a fault, jl_row fault)
  # No default value: a PC file with no power row is a fault. Each row goes to OUT/pc-state.tsv: label, name, want, got, ok.
  [ "${JL_PREFLIGHT:-0}" = 1 ] && return 0
  local f=$1 lab=${2:-leg} n w g bad=0 flt=0 any=0
  [ -r "$f" ] || { jl_row "pcstate $lab" fault "NO VERDICT" "no PC file $f"; return 2; }
  while read -r n w; do
    any=1
    case "$n" in
      power.cooler_boost) g=$(cat "$JL_COOLER" 2> /dev/null | tr -d "\r\n ") ;;
      power.cpu_governor) g=$(cat "${JL_GOV:-/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor}" 2> /dev/null | tr -d "\r\n ") ;;
      power.gpu_clock_lock) g=$(${JL_NVSMI:-nvidia-smi} --query-gpu=clocks.max.sm --format=csv,noheader,nounits 2> /dev/null | head -1 | tr -d " \r"); [ -n "$g" ] && [ "$g" = "${JL_GPU_MAXCLK:-}" ] && g=none ;;
      *) g="" ; flt=1 ;;
    esac
    [ -n "$g" ] || { flt=1; g=unreadable; }
    if [ "$g" = "$w" ]; then echo "$lab $n $w $g ok" >> "${OUT:-/tmp}/pc-state.tsv"; else bad=1; echo "$lab $n $w $g DIFF" >> "${OUT:-/tmp}/pc-state.tsv"; fi
  done < <(grep -E "^power\." "$f" | tr -d "\r")
  [ "$any" = 1 ] || { jl_row "pcstate $lab" fault "NO VERDICT" "the PC file $f has no power row (no default value)"; return 2; }
  [ "$flt" = 0 ] || { jl_row "pcstate $lab" fault "NO VERDICT" "a power row is not readable or has no reader (see pc-state.tsv)"; return 2; }
  [ "$bad" = 0 ] || { jl_row "pcstate $lab" nodata "NO DATA" "the box power state differs from the PC file (see pc-state.tsv); not a loss"; return 1; }
  return 0
}

jl_pairlane_env_refuse() {   # jl_pairlane_env_refuse [SWITCH WORDS]: STRATA_ONE_PAIR_LANE is profile data (architect section 15 (a)); an OS variable wins over the profile row (one_core.hpp pass 3, GAP-RS RS-OV-RESULT.txt), so NO job and NO leg sets it: REFUSED (exit 3).
  [ -z "${STRATA_ONE_PAIR_LANE:-}" ] || jl_refuse "STRATA_ONE_PAIR_LANE is set in the job environment: the OS variable wins over the pair profile row; the rates are profile data (section 15 (a))"
  case " $* " in *" STRATA_ONE_PAIR_LANE="*|*,STRATA_ONE_PAIR_LANE=*) jl_refuse "a leg switch sets STRATA_ONE_PAIR_LANE: no leg may set it; the row is in the pair profile (section 15 (a))" ;; esac
  return 0
}

jl_pair_profile_add() {   # jl_pair_profile_add PAIRFILE FACTS: appends the fact lines of FACTS (plain rows "key value", for example pair.lane.row) to the pair profile PAIRFILE (architect ruling 30 Nov 00:2x, section 15 (a)).
  # PAIR_LANE is profile data: the J2 job writes the row into the pair profile itself; no leg switch, no @ form, no step of the Adopter. Rule: a NEW file, then mv (the old file is never edited in place); a key that is already in PAIRFILE is replaced.
  # rc 0 = done; 1 = no pair profile or no facts. The new file has the rows of PAIRFILE without the keys of FACTS, then the rows of FACTS.
  local pf=$1 ff=$2 new
  [ -f "$pf" ] && [ -s "$ff" ] || return 1
  new=$pf.new.$$
  { awk 'NR == FNR { if ($1 != "" && $1 !~ /^#/) k[$1] = 1; next } !($1 in k)' "$ff" "$pf"; grep -v '^#' "$ff"; } > "$new" && mv "$new" "$pf"
}

jl_clkoff_state() {   # jl_clkoff_state WANT_SM WANT_MEM LABEL: the card clock offset (lever L5 CLKOFF, one/one_clkoff.sh show) against the offsets a leg needs
  # JL_CLKOFF_TOOL = the tool (default $JL_DIR/one/one_clkoff.sh). The job library never sets an offset (a set needs root: Mo's step). Row of the state: OUT/clkoff.tsv: label, want sm, want mem, got sm, got mem, ok|DIFF.
  # return 0 = equal; 1 = differs (jl_row nodata: the leg value is NO DATA, not a loss; the line has the one sudo command for Mo); 2 = no reading (jl_row fault). No default value.
  local ws=$1 wm=$2 lab=${3:-leg} tool=${JL_CLKOFF_TOOL:-$JL_DIR/one/one_clkoff.sh} o gs gm
  [ -r "$tool" ] || { jl_row "clkoff $lab" fault "NO VERDICT" "no clock offset tool $tool"; return 2; }
  o=$(bash "$tool" show 2> /dev/null | sed -n 's/^one_clkoff: gpc_offset_mhz=\(-\{0,1\}[0-9]*\) mem_offset_mhz=\(-\{0,1\}[0-9]*\).*/\1 \2/p' | head -1)
  gs=${o% *}; gm=${o#* }
  case "$gs$gm" in ''|*[!0-9-]*) jl_row "clkoff $lab" fault "NO VERDICT" "the card clock offset is not readable (one_clkoff.sh show gave no reading)"; echo "$lab $ws $wm unreadable unreadable FAULT" >> "${OUT:-/tmp}/clkoff.tsv"; return 2 ;; esac
  if [ "$gs" = "$ws" ] && [ "$gm" = "$wm" ]; then echo "$lab $ws $wm $gs $gm ok" >> "${OUT:-/tmp}/clkoff.tsv"; return 0; fi
  echo "$lab $ws $wm $gs $gm DIFF" >> "${OUT:-/tmp}/clkoff.tsv"
  jl_row "clkoff $lab" nodata "NO DATA" "the card clock offset is $gs / $gm, the leg needs $ws / $wm; a set needs root: Mo runs: sudo bash $tool set $ws $wm; not a loss"
  return 1
}
