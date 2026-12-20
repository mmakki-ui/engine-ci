#!/bin/bash
# stage_job.sh TAR TAR_SHA ANCHOR FIELDS... - the one generic stage script (RWR R3; 29 Nov 2026, desk\inkling2\EXIT\joblib). ASD-STE100.
# It replaces one stage script a package (stage143c.sh, stage144b.sh, stage153.sh, ...). Form: wf29-ms/b153/stage153.sh (= stage152 =
# stage137 = stage132) with the tar sha, the anchor and the job lines as ARGUMENTS, and the pre-stage check (job_lint.py prestage, the 6
# lines of RWR 5b) on every line BEFORE the hold. The anchor is a fixed-string job name (stage153.sh:26-27, :38; a "#" anchor, a "|"
# or a space is refused: the TR:145 regex defect). The job lines go in the order given, each --after the one before it.
#   TAR      the package tar (root = STAGE_A); it holds SHA256SUMS at the path STAGE_SUMS (relative to STAGE_A)
#   TAR_SHA  the sha256 of TAR (checked BEFORE the untar); ANCHOR an active queue line; FIELDS the fields files (paths under STAGE_A)
# Prestage arguments (env): PS_REHEARSE (rehearse.json of this tar), PS_SET (default the set file of record), PS_GAP, PS_BUILD_PASS;
#   PS_REHEARSAL_LINE=1 for the rehearsal line itself (prestage lines 1 and 4 need its own record: not applied).
# Order: refuse (anchor form, TIMED, queue.paused, tar sha, anchor active, names free) -> prestage on a temp untar of each line -> hold
#   (noclobber) -> backups -> untar -> sums -> the dry variable =1 of each job (its script and args from the fields) -> qadd check each line ->
#   qadd job each line (--after the anchor, then the line before) -> list -> the trap removes the hold (own text only). Full qadd output.
# Test overrides (desk mock only): STAGE_A, STAGE_QD, STAGE_PRESTAGE (the prestage command), STAGE_QADD (the qadd command).
set -u
[ -e "${STAGE_QD:-$HOME/bench}/TIMED" ] && { echo "REFUSED: a TIMED file exists (${STAGE_QD:-$HOME/bench}/TIMED); no process was started"; exit 3; }   # T7: builtins only, before any other command (no fork while TIMED exists)
DIR=$(cd "$(dirname "$0")" && pwd)   # the folder of this script and of lib.conf.json (data: the dry variable, the set file of record)
CONF=${JL_CONF:-$DIR/lib.conf.json}
conf() { python3 -I -c 'import json,sys; print(json.load(open(sys.argv[1]))[sys.argv[2]])' "$CONF" "$1"; }
DV=$(conf dry_var) || { echo "REFUSED: no dry_var in $CONF"; exit 3; }
A=${STAGE_A:-$(dirname "$DIR")}; QD=${STAGE_QD:-$HOME/bench}; TS=$(date +%H%M)
TAR=${1:?usage: stage_job.sh TAR TAR_SHA ANCHOR FIELDS...}; TAR_SHA=${2:?the tar sha256}; ANCHOR=${3:?the anchor: an active queue line}; shift 3
FIELDS=("$@"); [ ${#FIELDS[@]} -ge 1 ] || { echo "REFUSED: no fields file"; exit 3; }
SUMS=${STAGE_SUMS:-exit16/SHA256SUMS}
PS=${STAGE_PRESTAGE:-python3 -I -B $A/joblib/job_lint.py prestage}
QADD=${STAGE_QADD:-python3 -I install/qadd.py}
PS_SET=${PS_SET:-$(conf set_file_of_record)}
[ "${!DV:-0}" = 1 ] && { echo "DRY: refuse on the anchor form / TIMED / queue.paused / tar sha / anchor not active (fixed string) / used names; prestage (6 lines) on a temp untar of each of ${#FIELDS[@]} lines; hold (noclobber); backups; untar; sums $SUMS; the dry variable =1 of each job; qadd check each line; qadd job each line in order (--after $ANCHOR, then the line before); list; remove the hold (own text only)"; echo "DRY end: exit 0"; exit 0; }
case "$ANCHOR" in "#"* | *"|"* | *" "* | "") echo "REFUSED: anchor '$ANCHOR' is not a job name (a held '#' line, a '|' or a space is not an anchor)"; exit 3;; esac
[ -e "$QD/TIMED" ] && { echo "REFUSED: a TIMED file exists ($QD/TIMED)"; exit 3; }
[ -e "$QD/queue.paused" ] && { echo "REFUSED: queue.paused exists: $(head -c 200 "$QD/queue.paused")"; exit 3; }
[ -f "$TAR" ] || { echo "REFUSED: missing tar $TAR"; exit 3; }
GOT=$(sha256sum < "$TAR" | cut -c1-64)
[ "$GOT" = "$TAR_SHA" ] || { echo "REFUSED: tar sha $GOT is not $TAR_SHA (nothing was untarred)"; exit 3; }
echo "tar sha OK: $GOT"
cut -d"|" -f1 "$QD/queue.txt" | grep -q -x -F -- "$ANCHOR" || { echo "REFUSED: $ANCHOR is not an active line in $QD/queue.txt"; exit 3; }
TMP=$(mktemp -d); trap 'rm -rf "$TMP"' EXIT
tar xf "$TAR" -C "$TMP" --no-same-owner || { echo "REFUSED: the tar does not untar into a temp folder"; exit 3; }
NAMES=()
for f in "${FIELDS[@]}"; do
  n=$(python3 -I -c 'import json,sys; print(json.load(open(sys.argv[1]))["name"])' "$TMP/$f" 2> /dev/null) || { echo "REFUSED: $f is not a fields file in the tar"; exit 3; }
  if grep -q -E "(^|[ #])$n[|]" "$QD/queue.txt" || grep -q -x -F "$n" "$QD/queue.done" 2> /dev/null; then echo "REFUSED: name $n is used before"; exit 3; fi
  NAMES+=("$n")
done
echo "anchor: $ANCHOR; names free: ${NAMES[*]}"
# RULE 16 (architect 30 Nov 00:58): a library pin is valid only when every library test ran ON THAT PIN with 0 bad, and the pin of the staged tar is the pin of the test record. The record is joblib/PIN-<pin>.tests.txt (in the tar, or in the stage folder):
#   a line "pin <pin>" and at least 5 lines "test NAME pin <pin> pass N fail 0". No record, a test on another pin, or a fail count that is not 0 = REFUSED, nothing staged.
for f in "${FIELDS[@]}"; do
  for p in $(python3 -I -c 'import json,re,sys; print(" ".join(a for a in json.load(open(sys.argv[1])).get("args", []) if re.fullmatch(r"[0-9a-f]{16}", str(a))))' "$TMP/$f" 2> /dev/null); do
    R=$TMP/joblib/PIN-$p.tests.txt; [ -f "$R" ] || R=$A/joblib/PIN-$p.tests.txt
    [ -f "$R" ] || { echo "REFUSED: the pin $p of $f has no test record PIN-$p.tests.txt (rule 16: a library pin is valid only when every library test ran on it with 0 bad)"; exit 3; }
    { grep -q "^pin $p\$" "$R" && [ "$(grep -c '^test ' "$R")" -ge 5 ] && ! grep '^test ' "$R" | grep -v " pin $p pass " | grep -q . && ! grep '^test ' "$R" | grep -v ' fail 0$' | grep -q .; } || { echo "REFUSED: the test record $R is not 'every test on the pin $p with fail 0' (rule 16)"; exit 3; }
    [ ! -f "$TMP/joblib/JOBLIB.SHA256" ] || [ "$(sha256sum < "$TMP/joblib/JOBLIB.SHA256" | cut -c1-16)" = "$p" ] || { echo "REFUSED: the JOBLIB.SHA256 of the tar is not the pin $p of $f (rule 16: the staged tar pin is the test pin)"; exit 3; }
    # RULE 16c (architect 01:52): the pin covers EVERY file a stage tar takes. The record names the sha256 of one/SHA256SUMS ("file one/SHA256SUMS sha256 HEX"); that file lists the sha256 of each file of one/ (scripts, fields, env files,
    #   sets): the tar one/SHA256SUMS must be that file, and the files of the tar are checked against it (STAGE_SUMS below). The record also names JOBLIB.SHA256 ("file JOBLIB.SHA256 sha256 HEX").
    if [ -f "$TMP/one/SHA256SUMS" ]; then
      h1=$(awk '$1 == "file" && $2 == "one/SHA256SUMS" && $3 == "sha256" {print $4; exit}' "$R")
      [ -n "$h1" ] && [ "$(sha256sum < "$TMP/one/SHA256SUMS" | cut -c1-64)" = "$h1" ] || { echo "REFUSED: the one/SHA256SUMS of the tar is not the one named by the test record $R (rule 16c: the pin covers the files of the tar)"; exit 3; }
    fi
    # RULE 16 f (architect section 106): each sub-manifest of the tar (CONTENT-one / CONTENT-exit16 / CONTENT-exit17) is the one named by the record ("file CONTENT-one.SHA256 sha256 HEX")
    for cm in CONTENT-one.SHA256 CONTENT-one.PREFIX CONTENT-exit16.SHA256 CONTENT-exit17.SHA256; do
      [ -f "$TMP/joblib/$cm" ] || continue
      hc=$(awk -v n="$cm" '$1 == "file" && $2 == n && $3 == "sha256" {print $4; exit}' "$R")
      [ -n "$hc" ] && [ "$(sha256sum < "$TMP/joblib/$cm" | cut -c1-64)" = "$hc" ] || { echo "REFUSED: the sub-manifest $cm of the tar is not the one named by the test record $R (rule 16 f)"; exit 3; }
    done
    # RULE 16 f, N5c (30 Nov): a file that a window EXTENDS has no full sha256 line. CONTENT-one.PREFIX ("prefix SIZE SHA256 PATH", named by the record above) says: the first SIZE bytes of PATH have this sha256.
    #   The tar file may be longer (the window appended rows); it must not be shorter, and its first SIZE bytes must be the pin bytes. This is the only file class with a prefix check; every other file has a full sha256.
    if [ -f "$TMP/joblib/CONTENT-one.PREFIX" ]; then
      while read -r pk psz psha ppath; do
        [ "$pk" = prefix ] || continue
        case "$ppath" in /* | *..* | "") echo "REFUSED: CONTENT-one.PREFIX names the path '$ppath' (not a path inside the tar)"; exit 3 ;; esac
        [ -f "$TMP/$ppath" ] && [ "$(wc -c < "$TMP/$ppath")" -ge "$psz" ] && [ "$(head -c "$psz" "$TMP/$ppath" | sha256sum | cut -c1-64)" = "$psha" ]           || { echo "REFUSED: $ppath of the tar does not start with the $psz pin bytes named by CONTENT-one.PREFIX (rule 16 f, prefix check)"; exit 3; }
      done < "$TMP/joblib/CONTENT-one.PREFIX"
    fi
  done
done
for f in "${FIELDS[@]}"; do   # RWR 5b: the 6 lines, before the stage, on the files of this tar (the box paths map to the temp untar)
  $PS "$TAR" "$TMP/$f" ${PS_REHEARSAL_LINE:+--rehearsal-line} --rehearse "${PS_REHEARSE:-none}" --set "$PS_SET" --joblib "$A/joblib" ${PS_GAP:+--gap "$PS_GAP"} --qadd "$QD/install/qadd.py" \
     --timed "$QD/TIMED" --intruders "$QD/timed-intruders.jsonl" ${PS_BUILD_PASS:+--build-pass "$PS_BUILD_PASS"} --map "$A=$TMP" \
     || { echo "STOP: prestage refused $f; nothing staged"; exit 3; }
done
HOLD="REDACTED stage_job hold $(date +%T) pid $$"
( set -C; echo "$HOLD" > "$QD/queue.paused" ) 2> /dev/null || { echo "REFUSED: queue.paused appeared (another hold): $(head -c 200 "$QD/queue.paused")"; exit 3; }
trap 'rm -rf "$TMP"; [ "$(cat "$QD/queue.paused" 2> /dev/null)" = "$HOLD" ] && rm -f "$QD/queue.paused" && echo "hold removed $(date +%T)" || echo "hold NOT removed: queue.paused is not this hold"' EXIT
echo "hold set: $HOLD"
NB=0
for f in $(tar tf "$TAR" | grep -v '/$'); do
  f=${f#./}; [ -e "$A/$f" ] && cp -p "$A/$f" "$A/$f.before-stage-$TS" && NB=$((NB + 1)) && echo "backup $f.before-stage-$TS"
done
echo "backups: $NB"
tar xf "$TAR" -C "$A" --no-same-owner || { echo "untar failed"; exit 4; }
XP=; [ -f "$A/joblib/CONTENT-one.PREFIX" ] && XP=$(awk '$1 == "prefix" {print $4}' "$A/joblib/CONTENT-one.PREFIX" | tr "\n" ' ')      # N5c: the extended files are checked by the prefix check above, not by a full sha256 line
( cd "$A" && awk -v xp="$XP" 'BEGIN { n = split(xp, a, " "); for (i = 1; i <= n; i++) skip[a[i]] = 1 } { f = $2; sub(/^[*]/, "", f); if (!(f in skip)) print }' "$SUMS" | sha256sum -c --quiet ) && echo "stage sums OK ($(grep -c . "$A/$SUMS"); prefix files: ${XP:-none})" || { echo "stage sums BAD"; exit 4; }
for n in "${NAMES[@]}"; do   # W3: one file for each job name, so a second stage call cannot change the record of the first (jl_tar_sha reads stage-tar.JOB.sha256)
  echo "$TAR_SHA" > "$A/joblib/stage-tar.$n.sha256" && echo "stage tar sha written: $A/joblib/stage-tar.$n.sha256 (read by jl_tar_sha; the rehearse record names it)" || { echo "stage tar sha not written for $n"; exit 4; }
done
if [ -z "${PS_REHEARSAL_LINE:-}" ]; then   # RWR R2: the leg timeouts of the rehearsal of this tar go beside the job scripts (outside the tar sums)
  RT=$(dirname "${PS_REHEARSE:-/none}")/timeouts.env
  [ -f "$RT" ] || { echo "STOP: no $RT (the rehearsal timeouts); nothing queued"; exit 2; }
  for d in $(for f in "${FIELDS[@]}"; do dirname "$f"; done | sort -u); do cp "$RT" "$A/$d/timeouts.env" && echo "timeouts: $RT -> $A/$d/timeouts.env"; done
fi
for f in "${FIELDS[@]}"; do   # the dry run of each job with its own args (qadd G11 runs it again)
  read -r S ARGS < <(python3 -I -c 'import json,sys; f=json.load(open(sys.argv[1])); a=f.get("args") or []; s=f["script"]
if s.endswith("prestep_then.sh") and a: s, a = a[0], a[1:]
print(s, " ".join(a))' "$A/$f")
  out=$A/$(dirname "$f")/$(basename "$f" .fields.json)-dry.out
  ( env "$DV=1" bash $S $ARGS > "$out" 2>&1 ); rc=$?
  echo "== $f dry rc $rc"; tail -1 "$out" | cut -c1-200
  { [ "$rc" = 0 ] && ! grep -q "DRY  NOTE" "$out"; } || { echo "STOP: the dry run of $f failed or shows a G0 refusal (read $out); nothing queued"; exit 2; }
done
[ -e "$QD/TIMED" ] && { echo "REFUSED: a TIMED file appeared after the hold was set ($QD/TIMED); nothing queued; the hold is removed"; exit 3; }   # T5 state 8: TIMED after the hold
cd "$QD" || exit 1
for f in "${FIELDS[@]}"; do echo "=== qadd check $f ==="; $QADD check "$A/$f" 2>&1; rc=$?; echo "qadd check rc $rc"; [ "$rc" = 0 ] || { echo "STOP: qadd check $f refused; nothing queued"; exit 2; }; done
PREV=$ANCHOR; QUEUED=""
for i in "${!FIELDS[@]}"; do
  echo "=== qadd job ${FIELDS[$i]} --after $PREV ==="; $QADD job "$A/${FIELDS[$i]}" --after "$PREV" 2>&1; rc=$?; echo "qadd rc $rc"
  [ "$rc" = 0 ] || { echo "STOP: qadd ${FIELDS[$i]} failed; QUEUED:${QUEUED:- none}"; exit 2; }
  QUEUED="$QUEUED ${NAMES[$i]}"; PREV=${NAMES[$i]}
done
echo "=== active queue lines ==="
grep -v "^#" queue.txt | cut -d"|" -f1 | nl -ba | grep -F -e "$ANCHOR" $(printf -- '-e %s ' "${NAMES[@]}")
echo "QUEUED:$QUEUED"; date +%T
exit 0
