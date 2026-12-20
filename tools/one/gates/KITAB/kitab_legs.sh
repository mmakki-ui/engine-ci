# kitab_legs.sh (unit KIT-AB): the 3 legs of kitab_job.sh. Sourced by the job; not a script of its own. ASD-STE100.
# run_leg LEG PKG RUNDIR TAG. It needs HERE, JOB, R, ENGINE_DIR, REL, SUITE, CH, TRACE (1 = the warm run keeps the read trace).
# Leg a REUSES the kit of record ds-smoke-b7 (byte copy kit-smoke; kit-smoke-t = the same plus the read-trace rows) unchanged.
# Unit KIT-G4 (plan row 15, G4-PROBE): the 2 sides of a job can be 2 loops. (1) A package that holds ds.model-facts.txt is a package of the ONE loop (DS4_ONE_BIN=L):
# its start takes a copy of the kit folder with the 2 rows STRATA_ONE_MODEL and STRATA_DS4_SLOT_KEEP=0 (one_kit; the rule of D-KIT in derive_set, the form of
# box-steps-14dec-all3/s10_ds_pkg.sh:30-36); the kit of record is not changed. (2) The warm run W1 of side A sets the read-trace rows only when the binary of its
# package has a reader of DS4_READ_TRACE_OUT (trace_for): with STRATA_ONE_STRICT=1 a set row without a reader stops the engine (INT14-CARD-r0.md:85-87).
# Legs b and c REUSE dsv41_warm_once5.py and sess_caps2.json (tools/one/gates/G17P/kit2) and u0ds_tee.py, unchanged.
# The lock rows (unit KIT-AB-LOCK, ruling PASSLINE-P1-15dec.md 4.1) are DATA of the legs: kitab_score.py reads these lines, kitab_job.sh reads them with
# lock_field. A lock start (FA, FB, FA2) is a start of the leg in the load LOCK_LOAD with the sets LOCK_SETS; its measured window is LOCK_WIN
# (a window name of dsv41_warm_once5.py: one20 = the 20 requests of the two streams in one stream, ctx111k = the 111K read). An empty row = the leg
# has no lock row: a tip that does not repeat is a FAULT of the gate. Leg a repeats (its engine runs with --no-expert-cache already). Lines of the form
# NAME=value only (no quote, no space). The lever no-expert-cache=on is a set of dsv41_warm_once5.py (SETS, line 193): no new switch.
LOCK_LOAD_a=
LOCK_SETS_a=
LOCK_WIN_a=
LOCK_LOAD_b=one
LOCK_SETS_b=reserve-mib=200,no-expert-cache=on
LOCK_WIN_b=one20
# LOCK_KEEP_<leg>: the value of STRATA_DS4_SLOT_KEEP for the lock starts of the leg (empty = no row, the start keeps the launch default 1). Unit T12-G4B: fin-s1a-g4-b FAILED the lock
# (FB differed from FA in 6 answers, FA2 == FA) because FA (int14c, restore points) and FB (the one-park layer) reused different prefix depths (request 22: cache_n 6458 against 6970)
# and a different prefill split gives other bits. 0 = no conversation keep on both sides, as job-ds-ms4.sh does for its lock starts (CD-2: FA == FB bit for bit on the same binary).
# The timed starts keep the park: the row is read by the lock starts only.
LOCK_KEEP_a=
LOCK_KEEP_b=0
LOCK_KEEP_c=
LOCK_LOAD_c=main
LOCK_SETS_c=reserve-mib=200,no-expert-cache=on
LOCK_WIN_c=ctx111k
lock_field() {   # lock_field FIELD LEG: LOAD, SETS, WIN or KEEP of the lock row of the leg (empty = no lock row)
  local v=LOCK_$1_$2; echo "${!v:-}"
}
BC=/data/apps/build-dsv41/bench-cpulane
REPLAY_ROOT=$BC/replay
FROZEN_PROFILE=$REPLAY_ROOT/dsv41-v1/profiles/expert-profile.sweep-20261122-015730.neutral
ELOG=$HOME/.local/state/strata/launch/ista-das-coder-128k.engine.log

start_sampler() {   # start_sampler RUNDIR: card memory, system memory, pinned bytes, /proc/<pid>/io read_bytes & write_bytes, and store files size, each 2 s
  ( while sleep 2; do
      p=$(pgrep -x strata-dsv41 | head -1)
      printf '%s card_mib %s mem_avail_kb %s' "$(date +%s.%N)" "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)" "$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo)"
      if [ -n "$p" ]; then
        awk -F'[: \t]+' '/^(VmRSS|VmPin|VmLck):/ {printf " %s_kb %s", $1, $2}' /proc/$p/status 2>/dev/null
        awk -F'[: \t]+' '/^(read|write)_bytes:/ {printf " %s %s", $1, $2}' /proc/$p/io 2>/dev/null
        sds=$(tr '\0' '\n' < /proc/$p/environ 2>/dev/null | sed -n 's/^STRATA_ONE_PFX_DISK=//p; s/^STRATA_DS4_SLOT_DIR=//p' | grep -v -E '^(0|)$' | sort -u)
        {
          for sd in $sds; do
            [ -d "$sd" ] && find "$sd" -type f -printf '%s\n' 2>/dev/null
          done
        } | awk '{s+=$1; n++} END{printf " store_bytes %d store_files %d", s+0, n+0}'
      fi
      echo
    done > "$1/sampler.txt" ) & SP=$!
}
stop_sampler() { [ -n "$SP" ] && kill "$SP" 2>/dev/null; wait "$SP" 2>/dev/null; SP=; }

trace_reader() {   # trace_reader PKG: 0 when the binary of the package holds the name DS4_READ_TRACE_OUT (a reader of the 2 trace rows; the binary of the box unit BOX-BUILD-6: g4_bin.out:2-5)
  [ -x "$ENGINE_DIR/$REL-$1/strata-dsv41" ] && grep -a -q -F DS4_READ_TRACE_OUT "$ENGINE_DIR/$REL-$1/strata-dsv41"
}
trace_for() {   # trace_for RUN SIDE PKG: prints 1 for the warm run W1 of side A when the package can read the trace rows, else 0
  if [ "$1" = W1 ] && [ "$2" = A ] && trace_reader "$3"; then echo 1; else echo 0; fi
}
one_kit() {   # one_kit BASEKIT PKG DESTKIT: prints the kit folder of the start: BASEKIT itself, or (a package that holds ds.model-facts.txt = the ONE loop) DESTKIT, a copy of BASEKIT
  # with the 2 rows STRATA_ONE_MODEL=<package folder>/ds.model-facts.txt and STRATA_DS4_SLOT_KEEP=0 and the line of the set in KIT.sha256 made again (s10_ds_pkg.sh:30-36).
  # The kit of record must pass its own KIT.sha256 first: a changed file is never hidden by a new sum (rc 1).
  local b=$1 pd=$ENGINE_DIR/$REL-$2 k=$3 f
  [ -f "$pd/ds.model-facts.txt" ] || { echo "$b"; return 0; }
  ( cd "$b" && sha256sum -c --quiet KIT.sha256 ) > /dev/null 2>&1 || return 1
  mkdir -p "$k" || return 1
  for f in "$b"/*; do case "$f" in *.log) ;; *) cp -p "$f" "$k"/ || return 1 ;; esac; done
  sed -i -e '/^STRATA_ONE_MODEL=/d' -e '/^STRATA_DS4_SLOT_KEEP=/d' "$k/adopted-set.dsv41.smoke.env"
  printf '\nSTRATA_ONE_MODEL=%s/ds.model-facts.txt\nSTRATA_DS4_SLOT_KEEP=0\n' "$pd" >> "$k/adopted-set.dsv41.smoke.env"
  ( cd "$k" && sed -i '/ \*adopted-set\.dsv41\.smoke\.env$/d' KIT.sha256 && sha256sum -b adopted-set.dsv41.smoke.env >> KIT.sha256 && sha256sum -c --quiet KIT.sha256 ) > /dev/null 2>&1 || return 1
  echo "$k"
}

run_leg_a() {   # PKG RUNDIR TAG
  local p=$1 d=$2 runjob="$JOB-$3" kit=$HERE/kit-smoke rc out f
  [ "$TRACE" = 1 ] && kit=$HERE/kit-smoke-t
  kit=$(one_kit "$kit" "$p" "$d/kit") || { echo "the kit folder of package $p: one_kit failed (the kit of record fails KIT.sha256, or the copy)" > "$d/leg.log"; return 1; }
  start_sampler "$d"
  timeout -k 60 1700 bash "$kit/ds_smoke_job.sh" "$runjob" "$p" > "$d/leg.log" 2>&1; rc=$?
  stop_sampler
  out=$BC/results/bisect-$runjob
  for f in a.json a.u1.engine.log a.u1.steps.csv a.u1.env.gpu a.u1.env dp-summary.txt legs.out; do cp "$out/$f" "$d/" 2>/dev/null; done
  cp "$kit/$runjob.log" "$d/kit.log" 2>/dev/null
  cp "$d/a.u1.engine.log" "$d/engine.log" 2>/dev/null
  cp "$d/a.u1.steps.csv" "$d/steps.csv" 2>/dev/null
  cp "$d/a.u1.env.gpu" "$d/env.gpu" 2>/dev/null
  [ "$TRACE" = 1 ] && cp "$out"/a.u1.route.bin "$out"/a.u1.read-trace.tsv "$d/" 2>/dev/null
  # rc 0 = the key of record, rc 7 = another key: both are results (the answers are compared with run A)
  case $rc in 0|7) return 0 ;; *) return $rc ;; esac
}

run_leg_bc() {   # LEG PKG RUNDIR [LOAD SETS KEEP]: the timed start of the leg; a lock start passes the load, the sets and the keep value of its lock row (run_leg_lock)
  local kind=$1 p=$2 d=$3 m=${4:-} st=${5:-reserve-mib=200} kp=${6:-} lp pkgdir sw xp off rc
  lp=$REL-$p; pkgdir=$ENGINE_DIR/$lp
  [ -n "$m" ] || { m=main; [ "$kind" = b ] && m=two; }
  sw=$(bash "$HERE/kit-smoke/mk_side.sh" "$HERE/kit-smoke/adopted-set.dsv41.smoke.env" "$m" | tr ',' '\n' | grep -v '^REPLAY_PROF=' | sed "s#^STRATA_ONE_PROFILE=.*#STRATA_ONE_PROFILE=$pkgdir/one-profile.txt#; s#^STRATA_ONE_PAIR=.*#STRATA_ONE_PAIR=$pkgdir/pair-msi-stealth16-a1vig-ds.txt#" | paste -sd, -)
  if [ -f "$pkgdir/ds.model-facts.txt" ]; then
    sw=$(printf '%s\n' "$sw" | tr ',' '\n' | grep -v -E '^(STRATA_ONE_MODEL|STRATA_DS4_SLOT_KEEP)=' | paste -sd, -)
    sw="$sw,STRATA_ONE_MODEL=$pkgdir/ds.model-facts.txt"
  fi
  if [ "${LOCKRUN:-0}" = 1 ]; then
    sw=$(printf '%s\n' "$sw" | tr ',' '\n' | grep -v -E '^(STRATA_ONE_DRAFTER|DS4_CTXDRAFT|DS4_CTXDRAFT_POLICY)=' | paste -sd, -)
    sw="$sw,DS4_CTXDRAFT=0,DS4_CTXDRAFT_POLICY=0"
    if [ -n "$kp" ]; then   # the same keep state on both sides of the lock (row LOCK_KEEP_<leg>)
      sw=$(printf '%s\n' "$sw" | tr ',' '\n' | grep -v -E '^STRATA_DS4_SLOT_KEEP=' | paste -sd, -)
      sw="$sw,STRATA_DS4_SLOT_KEEP=$kp"
    fi
  fi
  sw="$sw,DS4_PLACE_HASH=1,DS4_TRACE_T=1,DS4_CTXDRAFT_LOG=$d/steps.csv,DS4_TRACE=$d/pick.route.bin"
  [ "$TRACE" = 1 ] && sw="$sw,DS4_READ_TRACE=1,DS4_READ_TRACE_OUT=$d/read-trace.tsv"
  printf '%s\n' "$sw" | tr ',' '\n' > "$d/side.txt"
  xp=$(printf '%s\n' "$sw" | tr ',' ' ')
  [ -z "${DSF_R5:-}" ] && [ -f "$HERE/dsv41_replay5.py" ] && xp="$xp DSF_R5=$HERE/dsv41_replay5.py"
  echo "$lp" > "$CH"; [ "$(cat "$CH")" = "$lp" ] || { echo ".chosen not set" > "$d/leg.log"; return 1; }
  off=$(stat -c %s "$ELOG" 2>/dev/null || echo 0)
  bash "$SUITE/envlog.sh" "$d/env" 3600 & EL=$!
  start_sampler "$d"
  if [ "$kind" = b ]; then
    env $xp DSF_CAPS="$HERE/sess_caps2.json" REPLAY="$REPLAY_ROOT/dsv41-v1" PROFILE="$FROZEN_PROFILE" REPLAY_PKG="$lp" SETS="$st" TOPK=5 STORE_GB=55 \
      timeout -k 60 1500 python3 -B "$HERE/u0ds_tee.py" "$d/requests.jsonl" "$HERE/dsv41_warm_once5.py" "$m" "$sw" "$d/warm-once.json" > "$d/leg.log" 2>&1
    rc=$?
  else
    env $xp DSF_MAIN_WINDOWS=ctx REPLAY="$REPLAY_ROOT/dsv41-long-v1" PROFILE="$FROZEN_PROFILE" REPLAY_PKG="$lp" SETS="$st" TOPK=5 STORE_GB=55 \
      timeout -k 60 1500 python3 -B "$HERE/u0ds_tee.py" "$d/requests.jsonl" "$HERE/dsv41_warm_once5.py" "$m" "$sw" "$d/warm-once.json" > "$d/leg.log" 2>&1
    rc=$?
  fi
  stop_sampler
  [ -n "$EL" ] && kill "$EL" 2>/dev/null; wait "$EL" 2>/dev/null; EL=
  tail -c +$((off + 1)) "$ELOG" > "$d/engine.log"
  return $rc
}

run_leg_lock() {   # LEG PKG RUNDIR: a lock start = the start of the leg in the load and with the sets of its lock row (the data above), no other change
  local ld st kp
  ld=$(lock_field LOAD "$1"); st=$(lock_field SETS "$1"); kp=$(lock_field KEEP "$1")
  [ -n "$ld" ] && [ -n "$st" ] || { echo "leg $1 has no lock row" > "$3/leg.log"; return 1; }
  run_leg_bc "$1" "$2" "$3" "$ld" "$st" "$kp"
}

run_leg() {   # LEG PKG RUNDIR TAG; LOCKRUN=1: a lock start (FA, FB, FA2)
  if [ "${LOCKRUN:-0}" = 1 ]; then run_leg_lock "$1" "$2" "$3"
  elif [ "$1" = a ]; then run_leg_a "$2" "$3" "$4"; else run_leg_bc "$1" "$2" "$3"; fi
}
