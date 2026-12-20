#!/bin/bash
# ds_dsn_gate.sh JOB [LEGS] - DSN NARROW JOB (5 Dec 2026; FABLE-RULING-REGR-5DEC.md section 31 item 1, lines 695-758): a copy of ds_g17_gate.sh (x5/G17P/kit2) with a new name. ASD-STE100. NOT RUN.
# DSN changes (marked DSN): (1) the new load kind coder = warm-up + 4 Coder rounds (DSF_MAIN_WINDOWS=coder, DSF_CODER_SETS=4), no 111K window, no DS4_TRACE_T; (2) the default legs are A:coder,B:coder,X1:coder,X2:coder (order A, B, X1, X2);
# (3) X2 must have the source set of B without the row STRATA_ONE_TRACE and no other change (G0); (4) the [one-lane] STATE lines of each load are printed after the load; (5) the summary is k17n_sum.py (new name). The kinds key, calib, main, two, ctx and e12 still work (desk test of the summary).
# Text of ds_g17_gate.sh follows. ds_g17_gate.sh: G17P PRODUCT FORM of ds_k17_gate.sh (copy with a new name; the K17 file is not changed): PRODUCT FORM = the profile of the PACKAGE folder, no STRATA_ONE_ALIAS row, G0 = DATA.sha256 in the package folder, KIT.sha256 of the kit (form of x5/W11/ds-smoke-r1f/ds_smoke_job.sh:32-41; FABLE-RULING-REGR-5DEC.md section 11 item 6). Text below is the K17 text. K17 DRAFT: the DeepSeek GATE job of the one engine, one job, fair. ASD-STE100. NOT RUN. Desk draft 5 Dec 2026.
# Plan: FABLE-PLAN-2040.md 19.3 row 17 (:1120), 19.4 (:1126-1136, step 17 = 32.7 min), 19.12.5 (scope B legs), unit K17 (19.11.1, 19.12.2).
# Queue line (after the CO review and the qadd intake): bash ds_g17_gate.sh dsv41-k17-r1f-1      (no environment on a queue line: the build is named by the data below)
# New file name. No shared script is changed: ds_final_dim3.sh, ds_sess_form1.sh, ds_key_leg.sh, dsv41_warm_once4.py stay as they are.
# REUSE (ported, not made again): G0 loop and pins, the load call, the after check: ds_final_dim3.sh:26-60, :61-100; the thermal gate, the fan state, the fixed-stop caps,
#   the CAPS CHECK: ds_sess_form1.sh:41-60, :96-130; the key leg: ds_k17_key.sh (copy of ds_key_leg.sh that runs the whole KEYSW set); mk_side.sh, set_check.py (called).
# NEW here: (1) one job with the order B A | A B (a drift of the card shows as a mirror); (2) a main load WITHOUT the v1 and long-v1 windows (dsv41_warm_once5.py,
#   DSF_MAIN_WINDOWS; 19.4 dropped-legs item 6); (3) the 2-session caps of sess_caps2.json (two requests were cut to 0.9 of the shortest answer seen);
#   (4) the E12 load: the Coder windows with DS4_TRACE_T=1 (token ids in the step log), e12_cmp.py names the first token that differs; (5) k17_sum.py rows.
# THE BUILD IS DATA: B_PKG = the package of the ONE commit (step 13 BUILD record), B_SET = the step 15 set file of DeepSeek (lane ON), from k17-build.txt or DIM_B_PKG / DIM_B_SET. The job refuses without both.
# Legs (own engine load each), TAG:KIND. Default: B:calib,B:key,B:main,A:main,A:two,B:two (6 legs; B:calib is the FIRST leg: FABLE-EXEC-5DEC.md:28, unit SWK). B:e12 is NOT in the default: 19.4 item 8 and the step 17 conditional make E12 a desk check first;
#   add it as the 2nd argument only when no step log of dim-6 / dim-7 holds the token ids: bash ds_k17_gate.sh JOB B:calib,B:key,B:main,A:main,A:two,B:two,B:e12
#   calib = the DeepSeek pair-rate calibration (SWK, FABLE-EXEC-5DEC.md:28; U10f point 4: one-calib-pair-ds-5 gave NO VERDICT because it had no CALIB_ROUTE_CMD and no machine record, one-calib-pair-ds-5.log).
#     It runs ds_route_cal.sh (the box copy of DS-ROUTECAL, sha16 a117cb0df6f6ccbc) on the B package with the B set, then one_calib.py pair ds and lane_map.py row (ds_one_job.sh calib_pair, calib_pairlane). It writes the pair file into the job folder only: it does not install it.
#     A calib fault is a CALIB row in k17_sum.py (report, no gate verdict). The key leg and the gate legs do not use the pair file, so the gate goes on. Time: no record on the box; the leg has a 1800 s timeout (BOUND).
#   key  = ds_k17_key.sh (t1_legs.py, 3 long + 3 short prompts, greedy, 64 tokens): the key must equal 1a5ee31d7e64f73f (record of the old binary); a miss stops the job (exit 7)
#   main = warm-up, 2 Coder rounds (C9 form: the plain step ms is a field of them), 111K read and answer          (19.4: 476 s a load)
#   two  = --parallel 2, warm-up, the 2-session window with the fixed token count (sess_caps2.json)                (19.4: 434 s and 449 s)
#   ctx  = warm-up and the 111K read and answer only (lever legs of 19.12.5: UB-T1/T2, the AOT compare)
#   e12  = warm-up and 2 Coder rounds with DS4_TRACE_T=1; round 1 against round 2 (card minutes 4.5 against the 19.4 bound 0-4: see REPORT open point 3; only on the named condition)
# TAG A = lanev50 with set v9 (old). TAG B = the one build. TAG X1..X3 = a candidate build or set (scope B lever, AOT generated build): DSG_X1_PKG, DSG_X1_SET ... (data, not code).
# Knobs: INK_DRY=1 (G0 and the plan; nothing runs), DIM_A_PKG, DIM_A_SET, DIM_B_PKG, DIM_B_SET, SESS_CAPS, SESS_TGATE (55), SESS_TGATE_MAX_S (900), K17_NOISE_PCT (1.41), K17_CALIB_TMO (1800, a positive integer: a bad value exits 2), PAIRLANE_BYTES (or the build file key PAIRLANE_BYTES: the ds4 body bytes for lane_map.py), DSG_TOOLS, DIM_OUT.
set -u
JOB=${1:?job name}; LEGSARG=${2:-A:coder,B:coder,X1:coder,X2:coder}; DRY=${INK_DRY:-0}
HERE=$(cd "$(dirname "$0")" && pwd); TOOLS=${DSG_TOOLS:-$HERE}
SETD=${DIM_SETD:-/data/apps/inkling2/one-lev/set-candidates}
A_PKG=${DIM_A_PKG:-lanev50}; A_SET=${DIM_A_SET:-$SETD/adopted-set.dsv41.v9.env}
# The build is data. A queue line has no environment (ds_one_job.sh header), so the CO writes the file k17-build.txt after step 15 (lines KEY=VALUE, no quotes):
#   B_PKG=<package of the one commit>  B_SET=<step 15 set file of DeepSeek>  and, for a lever or the generated build, X1_PKG= X1_SET= (X2, X3). The environment wins over the file.
BUILDF=${DIM_BUILD_FILE:-$HERE/k17n-build.txt}      # DSN: B_PKG, B_SET, X1_PKG (TEST package of unit DSP: a data row, the REDACTED sets it), X1_SET, X2_PKG, X2_SET      # G17P: B_PKG=dsv41-one-y-r1f (the package of the one commit d45f0c8), B_SET=adopted-set.dsv41.smoke.env (a name without a folder = a file of this kit folder)
bget() { [ -f "$BUILDF" ] && sed -n "s/^$1=//p" "$BUILDF" | tr -d ' \r' | head -1; }
B_PKG=${DIM_B_PKG:-$(bget B_PKG)}; B_SET=${DIM_B_SET:-$(bget B_SET)}
for x in X1 X2 X3; do eval "DSG_${x}_PKG=\${DSG_${x}_PKG:-\$(bget ${x}_PKG)}; DSG_${x}_SET=\${DSG_${x}_SET:-\$(bget ${x}_SET)}"; done
CAPS=${SESS_CAPS:-$HERE/sess_caps2.json}
TGATE=${SESS_TGATE:-55}; TGATE_MAX_S=${SESS_TGATE_MAX_S:-900}; NOISE=${K17_NOISE_PCT:-1.41}
REFKEY=1a5ee31d7e64f73f
# calib leg (SWK, body in k17_calib.sh): box tools of the DeepSeek pair calibration (ds_one_job.sh:242, :259-270 use the same files); all are data, none is a kit file
CALDIR=${DSG_CALIB_DIR:-/data/apps/inkling2/one}; CALTOOLS=${DSG_CALIB_TOOLS:-/data/apps/inkling2/tools/calib}; CALPC=${DSG_PC_FILE:-/data/apps/inkling2/pc/pc-msi-stealth16-a1vig.txt}
CALRECD=${DSG_PC_RECORDS:-/data/apps/inkling2/results/*calib-pc*/*/records}; CALSH=${DSG_CALIB_SHA:-a117cb0df6f6ccbc}; CALTMO=${K17_CALIB_TMO:-1800}
case "$CALTMO" in ''|*[!0-9]*|0|0[0-9]*) echo "K17_CALIB_TMO must be a positive integer of seconds without a leading zero (exit 2)"; exit 2 ;; esac
RES=${DS_RES:-/data/apps/build-dsv41/bench-cpulane/results}
OUTD=${DIM_OUT:-$HOME/bench/dsdim/$JOB}
SUITE=${DSS_SUITE:-$HOME/bench/suite}; DIR=${DSS_DIR:-$HOME/.local/share/strata/install/engine-dsv41}; REL=0.1.59-linux-x86_64-cuda-cuda13
REPLAY=${DSS_REPLAY:-/data/apps/build-dsv41/bench-cpulane/replay}
PROFILE=${DSS_PROFILE:-$REPLAY/dsv41-v1/profiles/expert-profile.sweep-20261122-015730.neutral}
ELOG=$HOME/.local/state/strata/launch/ista-das-coder-128k.engine.log
COOLER=$(python3 -I -c 'import json; print(json.load(open("/data/apps/inkling2/joblib/calib_probes.json"))["power_readers"]["cooler_boost"])' 2> /dev/null); COOLER=${COOLER:-/sys/devices/platform/msi-ec/cooler_boost}
say() { echo "$(date +%T) $JOB: $*"; }
refuse() { echo "REFUSED: $* (exit 3)"; exit 3; }
[ -n "$B_PKG" ] && [ -n "$B_SET" ] || refuse "B_PKG and B_SET (file $BUILDF or DIM_B_PKG / DIM_B_SET) name the one build and its set; both are required"
# ---- G17P PRODUCT FORM (the form of ds_smoke_job.sh:32-41): KIT.sha256 of the kit, one derived set for each one-build tag, the profile of the package folder
( cd "$HERE" && sha256sum -c --quiet KIT.sha256 ) > /dev/null 2>&1 || refuse "KIT.sha256 does not match the files of $HERE (a kit file changed)"
case "$B_SET" in /*) ;; *) B_SET=$HERE/$B_SET ;; esac
ENGINE_DIR=${DSS_DIR:-$HOME/.local/share/strata/install/engine-dsv41}; PREL=0.1.59-linux-x86_64-cuda-cuda13
PCREC=/data/apps/inkling2/pc/pc-msi-stealth16-a1vig.txt      # the PC record stays a box file (FABLE-RULING-REGR-5DEC.md section 11 item 6)
mkdir -p "${DIM_OUT:-$HOME/bench/dsdim/$JOB}/sets"
refuse_e() { echo "REFUSED: $* (exit 3)" >&2; exit 3; }      # derive_set runs in a subshell: its message goes to stderr
derive_set() {   # derive_set TAG PKG SETFILE -> prints the path of the derived set: PKG row = PKG, STRATA_ONE_PROFILE = the file of the package folder; D-KIT: a package that holds ds.model-facts.txt (a ONE loop package) also gets the rows STRATA_ONE_MODEL and STRATA_DS4_SLOT_KEEP=0
  local t=$1 pk=$2 sf=$3 d pd
  case "$pk" in dsv41-one-y-[a-z0-9]*) ;; *) refuse_e "package name [$pk] of tag $t is not dsv41-one-y-<tag> (the product form needs the package folder with DATA.sha256)" ;; esac
  [ -f "$sf" ] || refuse_e "no set file $sf for tag $t"
  grep -q -E '^STRATA_ONE_ALIAS=' "$sf" && refuse_e "set $sf has a row STRATA_ONE_ALIAS: the product form takes the alias table from the folder of the profile"
  grep -q -E '^STRATA_ONE_PAIR=' "$sf" && refuse_e "set $sf has a row STRATA_ONE_PAIR: a leg that reads the pair file of the box is refused (REGR 11 item 6)"
  grep -q -E '^STRATA_ONE_PROFILE=' "$sf" || refuse_e "set $sf has no row STRATA_ONE_PROFILE"
  pd=$ENGINE_DIR/$PREL-$pk; d=${DIM_OUT:-$HOME/bench/dsdim/$JOB}/sets/$t.$(basename "$sf")
  sed -e "s#^STRATA_ONE_PROFILE=.*#STRATA_ONE_PROFILE=$pd/one-profile.txt#" -e "s#^PKG=.*#PKG=$pk#" "$sf" > "$d"
  [ -f "$pd/ds.model-facts.txt" ] && { sed -i -e '/^STRATA_ONE_MODEL=/d' -e '/^STRATA_DS4_SLOT_KEEP=/d' "$d"; printf '\nSTRATA_ONE_MODEL=%s/ds.model-facts.txt\nSTRATA_DS4_SLOT_KEEP=0\n' "$pd" >> "$d"; }      # D-KIT rows
  echo "$d"
}
B_SRC=$B_SET      # DSN: the source set of B (before derive_set)
B_SET=$(derive_set B "$B_PKG" "$B_SET") || exit $?
for x in X1 X2 X3; do eval "xp=\${DSG_${x}_PKG:-}; xs=\${DSG_${x}_SET:-}"
  if [ -n "$xp" ] && [ -n "$xs" ]; then case "$xs" in /*) ;; *) xs=$HERE/$xs ;; esac; [ "$x" = X2 ] && DSG_X2_SRC=$xs; eval "DSG_${x}_SET=\$(derive_set \"$x\" \"$xp\" \"$xs\")" || exit $?; fi
done
# DSN G0: the X2 source set = the B source set without the row STRATA_ONE_TRACE and without comment lines (no other change); X2 has no STRATA_ONE_TRACE row
if [ -n "${DSG_X2_SET:-}" ] && case ",$LEGSARG," in *,X2:*) true ;; *) false ;; esac; then
  X2_SRC=${DSG_X2_SRC:-}
  if [ -n "$X2_SRC" ]; then
    grep -q -E '^STRATA_ONE_TRACE=' "$X2_SRC" && refuse "X2 source set $X2_SRC still has a row STRATA_ONE_TRACE"
    [ "$(grep -v -E '^[[:space:]]*#|^STRATA_ONE_TRACE=|^[[:space:]]*$' "$B_SRC" | tr -d '\r')" = "$(grep -v -E '^[[:space:]]*#|^[[:space:]]*$' "$X2_SRC" | tr -d '\r')" ] || refuse "X2 source set differs from the B source set by more than the row STRATA_ONE_TRACE"
    say "DSN G0: X2 set = B set without the row STRATA_ONE_TRACE (no other change)"
  fi
fi
BASE=${DP_BASE:-/data/apps/build-dsv41/bench-cpulane/results/bisect-ds-smoke-g2-1}      # the load-line baseline (FABLE-RULING-REGR-5DEC.md section 23 item 2): the legs of ds-smoke-g2-1
setof() { case "$1" in A) echo "$A_SET" ;; B) echo "$B_SET" ;; X1) echo "${DSG_X1_SET:-}" ;; X2) echo "${DSG_X2_SET:-}" ;; X3) echo "${DSG_X3_SET:-}" ;; *) echo "" ;; esac; }
pkgof() { case "$1" in A) echo "$A_PKG" ;; B) echo "$B_PKG" ;; X1) echo "${DSG_X1_PKG:-}" ;; X2) echo "${DSG_X2_PKG:-}" ;; X3) echo "${DSG_X3_PKG:-}" ;; *) echo "" ;; esac; }
modeof() { case "$1" in two) echo two ;; *) echo main ;; esac; }      # calib and key use the main side (set check only)
sideof() { local s; s=$(bash "$TOOLS/mk_side.sh" "$(setof "$1")" "$(modeof "$2")"); [ "$2" = e12 ] && s="$s,DS4_TRACE_T=1"; echo "$s"; }
IFS=',' read -r -a LL <<< "$LEGSARG"
say "build file $BUILDF ($( [ -f "$BUILDF" ] && sha256sum < "$BUILDF" | cut -c1-16 || echo none)); plan: A = $A_PKG (set $A_SET), B = $B_PKG (set $B_SET); legs: $LEGSARG; caps $CAPS; gate $TGATE C (max wait $TGATE_MAX_S s); noise unit $NOISE %; out $OUTD"
# ---- PINS of the kit files (checked in the dry run too; re-pin after any edit: sha256sum FILE)
pin() { [ "$(sha256sum < "$1" | cut -c1-64)" = "$2" ] || { echo "REFUSED: $1 is not the pinned file (exit 3)"; exit 3; }; }
pin "$HERE/dsv41_warm_once5.py" b4d981d8942ed77186243464d415910da8e3875b7f858204f0a20f05f335b117
pin "$CAPS" 3d47c75df0bf6735231e381fc436fab21a7cf645efbf8c9f8f7dab2a4039b6e0
pin "$HERE/k17n_sum.py" 5abdc4763a3f1be2af7efb5c17e1802f98d07df20f88c31b232f4c68af1d9302      # DSN: the new summary (the old k17_sum.py is not in this kit)
pin "$HERE/k17_calib.sh" 37512bac05dd8e7bcbde9a54072c324b6c62928bcbedaabc77d25a7a0fc74f5f
pin "$HERE/e12_cmp.py" 3f6ad52cff4fbdba1b4deb9ebddc478a0bd95cb3bb3d81734a90e940d8f2dc8d
pin "$HERE/ds_k17_key.sh" 60be8e14b14af69579bc8611469103cddcbc3bffaebbc7ba8b1bd5d73442d720
pin "$HERE/ds_g17_sum.py" ad3c28924b733b7ee52bf275d8d0d11b9b9adc444a5975bb0cc4521c71e6d54b
pin "$TOOLS/mk_side.sh" 9a55399b91d0a1f61650044f9e9e3b4901a3d6312bd4ad123550d3e768e01527
pin "$TOOLS/set_check.py" 6de63c2e965ad660a515b81adf42c590a2d8702cd7f6c8a3e86316aa9c3974e4
# ---- G0: every leg, before any engine starts
G0=0; NTWO=0
for l in "${LL[@]}"; do
  tag=${l%%:*}; kind=${l##*:}; SF=$(setof "$tag"); PK=$(pkgof "$tag")
  case "$kind" in key|main|two|ctx|e12|calib|coder) ;; *) echo "G0: leg $l has an unknown kind (calib, key, main, two, ctx, e12, coder)"; G0=1; continue ;; esac
  [ -n "$SF" ] && [ -f "$SF" ] && [ -n "$PK" ] || { echo "G0: leg $l has no set file or no package (tag $tag; set [$SF] pkg [$PK])"; G0=1; continue; }
  [ "$kind" = two ] && NTWO=$((NTWO + 1))
  M=$(modeof "$kind"); SWL=$(bash "$TOOLS/mk_side.sh" "$SF" "$M")        # the check is on the set side; the e12 switch is an intended extra (see below)
  python3 -I -B "$TOOLS/set_check.py" "$tag-$kind" "$SF" "$SWL" $([ "$M" = two ] && echo --multi) --pkg "$PK" || G0=1
  # one_sched.hpp:95 faults (engine start, exit 2) when STRATA_ONE_SCHED names a policy and DS4_INTERLEAVE=1 asks for another one: the named policy must be interleave
  SIDE_L=$(bash "$TOOLS/mk_side.sh" "$SF" "$M" | tr ',' '\n'); SC=$(printf '%s\n' "$SIDE_L" | grep -E '^STRATA_ONE_SCHED=' | tail -1 | cut -d= -f2); IL=$(printf '%s\n' "$SIDE_L" | grep -E '^DS4_INTERLEAVE=' | tail -1 | cut -d= -f2)
  if [ "$IL" = 1 ] && [ -n "$SC" ] && [ "$SC" != interleave ]; then echo "G0: leg $tag-$kind side has STRATA_ONE_SCHED=$SC with DS4_INTERLEAVE=1: the engine faults at start (one_sched.hpp:95, exit 2); use STRATA_ONE_SCHED=interleave in MULTI_SESSION (set v11 form)"; G0=1; fi
  [ "$kind" = e12 ] && echo "SET CHECK $tag-e12: intended extra DS4_TRACE_T=1 (token ids in the step log; bit 1 of ds4_trace_t.hpp:4; one session only)"
done
# lane ON in the one build (plan 19.3 row 17; decision D3): the row STRATA_ONE_LANE must be 1 or auto (set v10.one4: "1 or auto, 0 is a fault": ds4_one_lane.hpp:30-35); every candidate set X1..X3 of the legs too (the A set is the old v9: no lane row)
for t in $(printf '%s
' "${LL[@]}" | cut -d: -f1 | sort -u); do [ "$t" = A ] && continue; f=$(setof "$t")
  [ -n "$f" ] && grep -q -E '^STRATA_ONE_LANE=(1|auto)[[:space:]]*$' "$f" 2> /dev/null || { echo "G0: set of tag $t ($f) has no row STRATA_ONE_LANE=1 or =auto (the gate runs with the lane ON)"; G0=1; }
done
if [ "$NTWO" -gt 0 ]; then
python3 -I -B - "$CAPS" "$REPLAY/dsv41-v1/manifest.json" << 'PY' || G0=1
import json, sys
c = json.load(open(sys.argv[1])); m = json.load(open(sys.argv[2]))
f = [r["file"] for r in m["requests"] if r["file"].startswith("measure/")]
miss = [x for x in f if x not in c]; extra = [x for x in c if x not in f]
n = sum(c[x] for x in f if x in c)
print("CAPS CHECK: %d measure requests, %d caps, missing %s, extra %s; tokens a stream %d, two streams %d" % (len(f), len(c), miss, extra, n, 2 * n))
sys.exit(1 if (miss or extra) else 0)
PY
fi
# G17P: no path under /data/apps/inkling2/pc/ in a set of the job except the PC record; the data files of each one-build package (G0 of the product form)
for t in $(printf '%s
' "${LL[@]}" | cut -d: -f1 | sort -u); do f=$(setof "$t"); [ -f "$f" ] || continue
  bad=$(grep -v '^#' "$f" | grep -F '/data/apps/inkling2/pc/' | grep -v -F "$PCREC" || true)
  [ -z "$bad" ] || { echo "G0: set of tag $t ($f) names a box file under /data/apps/inkling2/pc/ other than the PC record: $bad"; G0=1; }
  [ "$t" = A ] && continue
  pd=$ENGINE_DIR/$PREL-$(pkgof "$t")
  grep -q -F "STRATA_ONE_PROFILE=$pd/one-profile.txt" "$f" || { echo "G0: set of tag $t has no STRATA_ONE_PROFILE inside the package folder $pd"; G0=1; }
  [ ! -f "$pd/ds.model-facts.txt" ] || { grep -q -F "STRATA_ONE_MODEL=$pd/ds.model-facts.txt" "$f" && grep -q -x 'STRATA_DS4_SLOT_KEEP=0' "$f"; } || { echo "G0: set of tag $t has no STRATA_ONE_MODEL=$pd/ds.model-facts.txt and STRATA_DS4_SLOT_KEEP=0 (the package holds ds.model-facts.txt: the ONE loop stops with exit 2 without the first row and with SLOT_KEEP=1)"; G0=1; }
  if [ "$DRY" = 1 ]; then echo "G0 DATA tag $t: in $pd run sha256sum -c DATA.sha256 and test one-profile.txt (not run in a dry run)"
  else
    if ( cd "$pd" && sha256sum -c --quiet DATA.sha256 ) > /dev/null 2>&1 && [ -f "$pd/one-profile.txt" ]; then echo "G0 DATA tag $t: sha256sum -c DATA.sha256 OK in $pd; one-profile.txt present"
    else echo "G0: tag $t: no DATA.sha256 in $pd, or it does not match, or no one-profile.txt (the package must be installed with p12)"; G0=1; fi
  fi
done
[ "$G0" = 0 ] || { say "G0 STOP: a SET CHECK diff, the CAPS CHECK or the lane row is not clean (exit 3)"; exit 3; }
say "G0 passed: the SET CHECK diff of all legs is empty, the lane row is ON, every request has a cap"
if [ "$DRY" = 1 ]; then
  say "DRY pins checked now: dsv41_warm_once5.py, the caps file, k17n_sum.py, ds_g17_sum.py, k17_calib.sh, e12_cmp.py, ds_k17_key.sh, mk_side.sh, set_check.py. Pinned at the real start: dsv41_replay5.py; packages under $DIR; profile $PROFILE; card free; the key script pins t1_legs.py (sha16 2e94cb58bae87d10)"
  for l in "${LL[@]}"; do tag=${l%%:*}; kind=${l##*:}
    say "DRY leg $tag-$kind package $(pkgof "$tag") side: $(sideof "$tag" "$kind")"
    case "$kind" in coder) say "DRY load $tag-$kind: DSF_MAIN_WINDOWS=coder DSF_CODER_SETS=4 (warm-up, coder-1 to coder-4; no ctx window; no DS4_TRACE_T), timeout 1200" ;; esac
  done
  say "DRY gate: each leg waits for the card at or under $TGATE C (max $TGATE_MAX_S s), writes LABEL.start; fans max for the whole job, auto at the end"
  say "DRY key cmd: KEYSW=<every DS4_* and STRATA_* row of the set> bash $HERE/ds_k17_key.sh $JOB-<TAG>-key key <pkg>   (key against $REFKEY; a miss = exit 7; no key line = exit 6; then SET CHECK AFTER on the applied env of a.json)"
  say "DRY calib cmd (body: bash $HERE/k17_calib.sh JOB LEG OUT SET PKG, then engine stop and orphan check): CALIB_JOB=$JOB CALIB_REC_DIR=OUT/<leg>.records SET_FILE=<B set> SET_SHA16=<sha16> DS_PKG=<B pkg> DS_DIR=$DIR DS_REL=$REL timeout -k 60 $CALTMO bash $CALDIR/ds_route_cal.sh (pin sha16 $CALSH); then cp all machine-*.jsonl of the last records folder ($CALRECD); python3 -I -B $CALTOOLS/one_calib.py pair ds RECORDS OUT; python3 -I -B $CALTOOLS/lane_map.py row --pair OUT/pair-*-ds.txt --pc $CALPC --engine ds4 ${PAIRLANE_BYTES:+--bytes N} --out OUT/pair-lane.facts; the pair file is NOT installed"
  say "DRY main cmd: env <side> DSF_MAIN_WINDOWS=coder,ctx DSF_CODER_SETS=2 REPLAY=$REPLAY/dsv41-v1 PROFILE=$PROFILE REPLAY_PKG=<pkg> SETS=reserve-mib=200 TOPK=5 STORE_GB=55 timeout -k 60 1800 python3 -B $HERE/dsv41_warm_once5.py main <side> OUT.json"
  say "DRY coder cmd: same as main with DSF_MAIN_WINDOWS=coder DSF_CODER_SETS=4 and no DS4_TRACE_T in the side, timeout 1200 (windows warm-up, coder-1 to coder-4)"
  say "DRY two cmd: same with DSF_CAPS=$CAPS and 'two', timeout 1200"
  say "DRY e12 cmd: same as main with DSF_MAIN_WINDOWS=coder and DS4_TRACE_T=1 in the side, timeout 1200; then python3 $HERE/e12_cmp.py B-e12.json"
  say "DRY load-line diff after each key leg: python3 -I $HERE/ds_g17_sum.py $RES/bisect-$JOB-<leg> $BASE $HERE/ds-record.json (rows STEP, STATE, CORE-STATE, VIA, RESOLVE; the [one-core] STATE line is named, not a FLAG alone)"
  say "DRY summary: python3 $HERE/k17n_sum.py <out> $LEGSARG $TGATE $NOISE"
  say "DRY end: nothing ran on the card"; exit 0
fi
pin "$SUITE/dsv41_replay5.py" 67cce6b6ee8eede085bae8edcdfebb42bfbb7220e22000623bf753989d6b19bb
[ -f "$PROFILE" ] || refuse "no frozen profile $PROFILE"
for l in "${LL[@]}"; do tag=${l%%:*}; p=$(pkgof "$tag"); [ -x "$DIR/$REL-$p/strata-dsv41" ] || refuse "no package $p"; done
. "$SUITE/mem_guard.sh" || { echo "no mem_guard.sh"; exit 1; }
mkdir -p "$OUTD"; T0=$(date +%s)
trap 'host-profile fans auto > /dev/null 2>&1; echo "$REL" > "$DIR/.chosen"; rm -f "$RES"/.rp.*; say "release engine chosen again, fans auto"' EXIT
guard_stop() { echo "$1" > "$OUTD/.guard"; STRATA_NO_HANDOVER=1 STRATA_COMPONENTS_DIR=/data/apps/strata/components-0.2.13 /data/apps/strata/terminal/0.1.59.1/bin/strata launch --stop > /dev/null 2>&1 & sleep 10; pkill -TERM -x strata-dsv41; }
wait_card() { for i in $(seq 1 60); do [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] && break; sleep 2; done; }
fan_sampler() { local end=$(( $(date +%s) + $2 )); while [ "$(date +%s)" -lt "$end" ]; do echo "$(date +%s.%N) cooler $(tr -d '\r\n ' < "$COOLER" 2> /dev/null) rpm $(sensors 2> /dev/null | grep -E '^fan[0-9]' | awk '{print $2}' | tr '\n' ' ')" >> "$1"; sleep 5; done; }
gate_wait() {   # gate_wait LABEL: the card at or under TGATE C (max TGATE_MAX_S s); writes LABEL.start (the form of ds_sess_form1.sh)
  local t0 t w=0 ok=0 line
  t0=$(date +%s)
  while :; do
    t=$(nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader,nounits 2> /dev/null | head -1 | tr -d ' ')
    if [ -n "$t" ] && [ "$t" -le "$TGATE" ]; then ok=1; break; fi
    w=$(( $(date +%s) - t0 )); [ "$w" -ge "$TGATE_MAX_S" ] && break
    sleep 5
  done
  w=$(( $(date +%s) - t0 ))
  line=$(nvidia-smi --query-gpu=temperature.gpu,clocks.sm,clocks_event_reasons.active,power.draw --format=csv,noheader 2> /dev/null | head -1 | tr -d ' ' | awk -F, '{printf "temp=%s sm=%s reasons=%s power=%s", $1, $2, $3, $4}')
  echo "$line cooler=$(tr -d '\r\n ' < "$COOLER" 2> /dev/null) rpm=$(sensors 2> /dev/null | grep -E '^fan[0-9]' | awk '{print $2}' | tr '\n' ',') gate_ok=$ok waited_s=$w" > "$OUTD/$1.start"
  say "THERMAL GATE $1: $(cat "$OUTD/$1.start") (limit $TGATE C)"
}
host-profile apply > /dev/null 2>&1; host-profile fans max > /dev/null 2>&1
say "fans: cooler_boost=$(tr -d '\r\n ' < "$COOLER" 2> /dev/null) (the PC state of the exit sets: on); set back to auto at the end"
RC=0
for l in "${LL[@]}"; do
  tag=${l%%:*}; kind=${l##*:}; M=$(modeof "$kind"); SF=$(setof "$tag"); PKG=$(pkgof "$tag"); LP=$REL-$PKG
  SW=$(sideof "$tag" "$kind"); L=$tag-$kind; S=$(date +%s)
  wait_card; rm -f "$OUTD/.guard"
  gate_wait "$L"
  bash "$SUITE/envlog.sh" "$OUTD/$L.env" 3700 & EL=$!
  fan_sampler "$OUTD/$L.fans" 3700 & FS=$!
  ( mem_guard_watch "$JOB $L" guard_stop ) & G=$!
  off=$(stat -c %s "$ELOG" 2> /dev/null || echo 0)
  case "$kind" in
    key)
      KSW=$(bash "$TOOLS/mk_side.sh" "$SF" main | tr ',' '\n' | grep -v '^REPLAY_PROF=' | paste -sd, -)   # the WHOLE set of this build (A: v9, B: the step 15 set)
      KEYSW=$KSW timeout -k 20 600 bash "$HERE/ds_k17_key.sh" "$JOB-$L" key "$PKG" 2>&1 | tee "$OUTD/$L.log" | grep -a -E "BISECT|FAIL|REFUSED"
      lrc=${PIPESTATUS[0]}; grep -a -m1 "^BISECT" "$OUTD/$L.log" > "$OUTD/$L.key" 2> /dev/null
      # applied env of the key leg (t1_legs.py writes legs.u1.env into a.json) against the set file; the 4 instrument keys of the key script are taken out
      python3 -I -B - "$RES/bisect-$JOB-$L/a.json" "$OUTD/$L.applied.json" << 'PY' 2> /dev/null
import json, sys
e = dict(json.load(open(sys.argv[1]))["legs"]["u1"]["env"])
for k in ("DS4_PLACE_HASH", "DS4_TRACE", "DS4_CTXDRAFT_LOG", "DS4_PROF"):
    e.pop(k, None)
json.dump({"env_applied": e}, open(sys.argv[2], "w"))
PY
      ;;
    calib)
      # the body is k17_calib.sh (testable on the desk); PAIRLANE_BYTES comes from the environment or from the build file
      CALDIR="$CALDIR" CALTOOLS="$CALTOOLS" CALPC="$CALPC" CALRECD="$CALRECD" CALSH="$CALSH" CALTMO="$CALTMO" DS_DIR="$DIR" DS_REL="$REL" PAIRLANE_BYTES="${PAIRLANE_BYTES:-$(bget PAIRLANE_BYTES)}"         bash "$HERE/k17_calib.sh" "$JOB" "$L" "$OUTD" "$SF" "$PKG"
      lrc=$? ;;
    main|ctx|e12|two|coder)
      echo "$LP" > "$DIR/.chosen"; [ "$(cat "$DIR/.chosen")" = "$LP" ] || { say "leg $L: .chosen not set"; RC=1; kill $G $EL $FS 2> /dev/null; break; }
      NS=2; case "$kind" in coder) MW=coder; LOADK=main; LIM=1200; NS=4 ;; main) MW=coder,ctx; LOADK=main; LIM=1800 ;; ctx) MW=ctx; LOADK=main; LIM=1200 ;; e12) MW=coder; LOADK=main; LIM=1200 ;; two) MW=coder,ctx; LOADK=two; LIM=1200 ;; esac
      env $(printf '%s\n' "$SW" | tr ',' ' ') DSF_MAIN_WINDOWS=$MW DSF_CODER_SETS=$NS DSF_CAPS="$CAPS" REPLAY="$REPLAY/dsv41-v1" PROFILE="$PROFILE" REPLAY_PKG="$LP" SETS=reserve-mib=200 TOPK=5 STORE_GB=55 \
        timeout -k 60 $LIM python3 -B "$HERE/dsv41_warm_once5.py" "$LOADK" "$SW" "$OUTD/$L.json" 2>&1 | tee "$OUTD/$L.log" | grep -a -E "WINDOW|FIXED|SCHED APPLIED|LOAD ERROR|REFUSED|replay_manifest"
      lrc=${PIPESTATUS[0]}
      tail -c +$((off + 1)) "$ELOG" 2> /dev/null > "$OUTD/$L.engine.log"
      grep -a -E '\[one-lane\] STATE' "$OUTD/$L.engine.log" 2> /dev/null | cut -c1-300 | sed "s#^#$L: #" ;;      # DSN: the [one-lane] STATE lines of the load are in the job log
  esac
  kill $G $EL $FS 2> /dev/null; wait $G $EL $FS 2> /dev/null
  say "LEGTIME $L $(( $(date +%s) - S )) s rc $lrc"
  [ -f "$OUTD/.guard" ] && { say "GUARDED: $(cat "$OUTD/.guard")"; RC=4; break; }
  if [ "$kind" = calib ]; then
    [ "$lrc" = 0 ] || say "CALIB FAULT: leg $L rc $lrc (a report row, not a gate fault: the gate legs do not use the pair file)"
    # engine stop and orphan check (ds_route_cal.sh:5 expects the caller to give "timeout, engine stop"; jl_leg of joblib.sh:170-176): the next leg is the identity key leg and needs a free card
    STRATA_NO_HANDOVER=1 STRATA_COMPONENTS_DIR=/data/apps/strata/components-0.2.13 /data/apps/strata/terminal/0.1.59.1/bin/strata launch --stop > /dev/null 2>&1; sleep 5
    pkill -TERM -x strata-dsv41 2> /dev/null; wait_card
    if [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2> /dev/null)" ]; then
      pkill -KILL -x strata-dsv41 2> /dev/null; wait_card
      [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2> /dev/null)" ] || { say "CALIB ORPHAN: a process still holds the card after leg $L and the engine stop; the job stops (exit 6)"; RC=6; break; }
      say "CALIB ORPHAN: an engine process held the card after leg $L; it was killed and the card is free"
    fi
    continue
  fi
  [ "$lrc" = 0 ] || RC=1
  if [ "$kind" = key ]; then
    [ -s "$OUTD/$L.key" ] || { say "KEY LEG FAULT: leg $L printed no BISECT line (rc $lrc; 127 = the key script is missing); the job stops (exit 6)"; RC=6; break; }
    grep -q "verdict=SAME" "$OUTD/$L.key" 2> /dev/null || { say "KEY MISS: leg $L did not give verdict=SAME against $REFKEY (rc $lrc); the job stops (exit 7)"; RC=7; break; }
    [ -s "$OUTD/$L.applied.json" ] || { say "KEY LEG FAULT: leg $L has no applied env (no a.json); the job stops (exit 6)"; RC=6; break; }
    # G17P: the load-line diff of the key leg against ds-smoke-g2-1 (REGR section 23 item 2): rows STEP, STATE, CORE-STATE, VIA, RESOLVE (ds_g17_sum.py, rows only, exit 0)
    python3 -I "$HERE/ds_g17_sum.py" "$RES/bisect-$JOB-$L" "$BASE" "$HERE/ds-record.json" 2>&1 | tee "$OUTD/$L.dp-summary.txt"
    python3 -I -B "$TOOLS/set_check.py" "$L AFTER" "$SF" "$(bash "$TOOLS/mk_side.sh" "$SF" main)" --applied "$OUTD/$L.applied.json" --pkg "$PKG" || { say "SET CHECK AFTER diff: the job stops"; RC=5; break; }
    continue
  fi
  [ -s "$OUTD/$L.json" ] || { say "LOAD FAULT: leg $L left no result file (rc $lrc); the job stops"; RC=6; break; }
  AP="$OUTD/$L.json"
  if [ "$kind" = e12 ]; then      # the intended extra DS4_TRACE_T=1 is taken out of the applied env before the check
    AP="$OUTD/$L.applied.json"
    python3 -I -B - "$OUTD/$L.json" "$AP" << 'PY'
import json, sys
r = json.load(open(sys.argv[1])); e = dict(r.get("env_applied") or {}); e.pop("DS4_TRACE_T", None); json.dump({"env_applied": e}, open(sys.argv[2], "w"))
PY
  fi
  python3 -I -B "$TOOLS/set_check.py" "$L AFTER" "$SF" "$(bash "$TOOLS/mk_side.sh" "$SF" "$M")" $([ "$M" = two ] && echo --multi) --applied "$AP" --pkg "$PKG" || { say "SET CHECK AFTER diff: the job stops"; RC=5; break; }
  if [ "$kind" = e12 ]; then
    python3 -I -B "$HERE/e12_cmp.py" "$OUTD/$L.json" | tee "$OUTD/$L.e12.txt"; erc=${PIPESTATUS[0]}
    [ "$erc" = 0 ] || { say "E12 not clean (rc $erc: 1 = FIRST DIFF, 2 = NO DATA): $(cat "$OUTD/$L.e12.txt")"; [ "$RC" = 0 ] && RC=8; }
  fi
done
say "CARD MINUTES: $(( ($(date +%s) - T0 + 30) / 60 ))"
python3 -I -B "$HERE/k17n_sum.py" "$OUTD" "$LEGSARG" "$TGATE" "$NOISE" "$RC"
exit $RC
