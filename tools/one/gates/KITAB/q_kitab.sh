#!/bin/bash
# q_kitab.sh JOB LEG PKG_A PKG_B MODE VER WAIT_S (unit KIT-AB; unit U5A uses it for its candidate). Desk side, in WSL.
# ONE queue card job = one leg of the DeepSeek pass line (box kit kitab-VER, see kitab_install.sh): prestep_then.sh, then kitab_job.sh.
# CARD-BUSY on the desk before the queue line, removed after the end line. No ssh login while the job runs, as far as the estimate
# WAIT_S is right: the first poll is after WAIT_S seconds, then each 600 s. The results come to ../box-steps-14dec-kitab/JOB.
# A second set of 8 runs (only when a value fails) makes the job about 2 times longer: CARD-BUSY stays until the end line.
# MODE lock (unit KIT-AB-LOCK): JOB names an EXISTING job of the box; the queue job is JOB-lock (the queue refuses a name that it holds); the lock starts FA, FB
# (and FA2 when the scorer asks) go into the folder of JOB and only the new runs and the new score come back to $OUT/JOB.
# CARD-BUSY: taken with noclobber (it fails when the file exists), removed at the end ONLY when it still holds the own line (KITAB_DESK = another desk folder, for the tests).
# Example (calibration): bash q_kitab.sh kitab-a-1 a dsv41-one-y-u0ds dsv41-one-y-u0ds full r1 2100
set -u
D=${KITAB_DESK:-/redacted/claude-transcripts/portable-ai-drive/desk/qwen4}; OUT=$D/box-steps-14dec-kitab
O="-o BatchMode=yes -o ConnectTimeout=20"
[ $# -eq 7 ] || { echo "usage: q_kitab.sh JOB a|b|c PKG_A PKG_B full|reh|rehB|lock VER WAIT_S"; exit 2; }
JOB=$1; LEG=$2; PKGA=$3; PKGB=$4; MODE=$5; VER=$6; WAIT=$7
case "$LEG" in a) TO=14400; MIN=30 ;; b) TO=21600; MIN=75 ;; c) TO=18000; MIN=45 ;; *) echo "leg must be a, b or c"; exit 2 ;; esac
ONE_TO=3600; ONE_MIN=8      # the row of ONE start (the modes reh and rehB; rehB = one start of side B, unit KIT-G4)
case "$MODE" in reh|rehB) TO=$ONE_TO; MIN=$ONE_MIN ;; esac
# a lock job = at most 3 starts (FA, FB, FA2), each with the time of the row of one start; 2 starts when FB equals FA
QJOB=$JOB; [ "$MODE" = lock ] && { QJOB=$JOB-lock; TO=$((3 * ONE_TO)); MIN=$((2 * ONE_MIN)); }
F=/data/apps/one-engine/kitab-$VER
n=0
OWN="c5f53a7f unit ${CARD_UNIT:-KIT-AB}: DeepSeek pass-line leg $LEG job $QJOB (queue), started $(date '+%F %T %Z')"
until ( set -o noclobber; echo "$OWN" > "$D/CARD-BUSY" ) 2>/dev/null; do
  echo "CARD-BUSY: $(cat "$D/CARD-BUSY" 2>/dev/null) - wait 180 s ($(date +%T))"; sleep 180; n=$((n+1)); [ $n -ge 40 ] && { echo "REFUSED: CARD-BUSY for 2 hours"; exit 3; }
done
release() {   # the file goes only when it holds the own line (the unit name and the job): a line of another owner stays
  if [ "$(cat "$D/CARD-BUSY" 2>/dev/null)" = "$OWN" ]; then rm -f "$D/CARD-BUSY"; echo "CARD-BUSY removed $(date +%T)"
  else echo "CARD-BUSY is not my line: kept ($(cat "$D/CARD-BUSY" 2>/dev/null))"; fi
}
trap release EXIT
ssh $O box "bash -s -- $JOB $LEG $PKGA $PKGB $MODE $F $TO $MIN $QJOB" <<'EOS' || { echo "queue add failed rc $?"; exit 1; }
set -eu
JOB=$1; LEG=$2; PKGA=$3; PKGB=$4; MODE=$5; F=$6; TO=$7; MIN=$8; Q=$9      # JOB = the job folder (the argument of kitab_job.sh), Q = the queue job (JOB, or JOB-lock)
ls ~/bench/TIMED* >/dev/null 2>&1 && { echo "refused: a TIMED file exists"; exit 100; }
grep -qF "$Q" ~/bench/queue.txt ~/bench/queue.done ~/bench/queue.failed 2>/dev/null && { echo "refused: job name $Q is in a queue file"; exit 1; }
[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] || { echo "refused: a card program runs"; exit 1; }
( cd "$F" && sha256sum -c --quiet LEG.sha256 ) || { echo "the kit fails LEG.sha256"; exit 1; }
INK_DRY=1 bash "$F/kitab_job.sh" "$JOB" "$LEG" "$PKGA" "$PKGB" "$MODE" | tail -1
cat > "$F/$Q.pred.jsonl" <<EOF
{"id": "pred:$Q:1", "made_at": "$(date -Iseconds)", "job": "$Q", "item": "I11", "plan_item": "desk unit KIT-AB (14 Dec 2026): the job of the pass line of CORE-REDESIGN-14dec.md section 6.1, leg $LEG, mode $MODE", "tag": "desk; [E] structural; no emulator row", "inputs": "DS-STREAM-TEST-r0 (kit leg 105 to 221 s), U0-DS u0ds-a1 (466 s a long-v1 leg)", "emulator": "none: a measure", "band": "per leg", "measures": [{"key": "legs", "unit": "count", "value": 1, "band": [1, 1], "falsifier": "another count"}, {"key": "card_minutes", "unit": "min", "value": $MIN, "band": [2, $((TO / 60))], "falsifier": "outside the band"}], "claim": "see the text of $Q.fields.json"}
EOF
cat > "$F/$Q.fields.json" <<EOF
{
 "name": "$Q",
 "folder": "$F",
 "item": "I11",
 "q": "Q4",
 "type": "probe",
 "card": "yes",
 "step": "S2b",
 "script": "/data/apps/inkling2/batch/prestep_then.sh",
 "measure": "read",
 "pred": "$F/$Q.pred.jsonl#pred:$Q:1",
 "args": ["$F/kitab_job.sh", "$JOB", "$LEG", "$PKGA", "$PKGB", "$MODE"],
 "timeout": $TO,
 "text": "Unit KIT-AB: the DeepSeek pass line leg $LEG (a = kit leg ds-smoke-b7, b = 2 sessions dsv41-v1 capped, c = long context ctx128), baseline package $PKGA, candidate package $PKGB, mode $MODE (full = warm run and 8 starts A A B A B A B A, plus 3 B when the first set fails; reh = one run). The job only measures. No engine code changed."
}
EOF
cd "$F"
python3 ~/bench/install/qadd2.py check "$Q.fields.json" 2>&1 | grep -v 'qadd WARN' | tail -2 | cut -c1-200
QADD_SIDE_WINDOW=5 python3 ~/bench/install/qadd2.py job "$Q.fields.json" 2>&1 | grep -v 'qadd WARN' | tail -2 | cut -c1-200
grep -qF "$Q" ~/bench/queue.txt ~/bench/queue.done ~/bench/queue.log || { echo "no queue line"; exit 1; }
date
EOS
echo "$QJOB queued $(date +%T); first poll in $WAIT s"
sleep "$WAIT"
done_line() { ssh $O box "grep -qE ' end +$QJOB( |\$)|(not started|FAILED|REFUSED) .*$QJOB|$QJOB not started' ~/bench/queue.log"; }
for i in $(seq 1 40); do
  done_line && break
  echo "not at its end yet $(date +%T) (poll $i)"; sleep 600
done
if ! done_line; then echo "the job has no end line: CARD-BUSY stays"; trap - EXIT; exit 4; fi
mkdir -p "$OUT/$JOB"
if [ "$MODE" = lock ]; then
  # the folder of the job JOB is in this kit or in another kit folder of the box (kitab_job.sh looks the same way): only the new runs and the new scores come back
  RD=$(ssh $O box "ls -d /data/apps/one-engine/kitab-*/res/$JOB 2>/dev/null | head -1")
  [ -n "$RD" ] || echo "no result folder of $JOB"
  ssh $O box "cd $RD && tar -cf - --exclude='*.route.bin' --exclude='read-trace.tsv' run-F* score-*.json job.txt" | tar -xf - -C "$OUT/$JOB" || echo "no lock runs"
else
  ssh $O box "cd $F/res && tar -cf - --exclude='*.route.bin' --exclude='read-trace.tsv' --exclude='a.u1.read-trace.tsv' $JOB" | tar -xf - -C "$OUT" || echo "no result folder"
  ssh $O box "cd $F/res/$JOB && tar -cf - \$(ls run-W1A/*.route.bin run-W1A/*read-trace.tsv 2>/dev/null) 2>/dev/null" | tar -xf - -C "$OUT/$JOB" 2>/dev/null || echo "no trace files"
fi
scp -q $O "box:$F/$QJOB.log" "$OUT/$JOB/queue-job$([ "$MODE" = lock ] && echo -lock).log" || echo "no queue job log"
ssh $O box "grep -E '$QJOB' ~/bench/queue.log | cut -c1-220; ls ~/bench/TIMED* 2>/dev/null; cat \$HOME/.local/share/strata/install/engine-dsv41/.chosen; grep -F '$QJOB' ~/bench/timed-intruders.jsonl 2>/dev/null | grep -c intruder" > "$OUT/$JOB/queue.log"
cat "$OUT/$JOB/queue.log"
grep -a -E 'run [0-9WF]+[A-Z]* side|^run |SCORE|JOB VERDICT|REFUSED|fault|fail:|nodata:|NEED' "$OUT/$JOB/queue-job$([ "$MODE" = lock ] && echo -lock).log" | cut -c1-260
echo "leg $JOB done $(date +%T)"
