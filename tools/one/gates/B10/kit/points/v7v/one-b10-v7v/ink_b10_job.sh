#!/bin/bash
# ink_b10_job.sh (unit B10-K, 5 Dec 2026): the bisect job of FABLE-RULING-REGR-5DEC.md section 25 item 4, package ink-one-v7v, form box. Made by x5/B10/kit/mk_k16b.py from the output of x5/G16P/mk_k16p.py (ink_g16p_job.sh of the same options): one new mode k16bis (12 legs of one package, a stop rule) and no other change.
# ink_g16p_job.sh (K16 gate kit, unit G16P, 5 Dec 2026, FABLE-PLAN-2040 19.12 K16): made by x5/G16P/mk_k16p.py (derived from x5/K16/mk_k16.py; option --pkgform = product form) from exec/fin/one-fin/ink_fin_job.sh (job ink-final-dim-1) + k16_block.sh. Modes k16gate k16sba k16sbb k16j7 k16aot k16q: see the block "K16" below. Every other mode = the parent. The job only measures.
# ink_fin_job.sh (ink-final-dim-1, 1 Dec 2026; base exec/laneb1c ink_one_job.sh + the LEARN=off line of exec/dim128) JOB MODE LIBPIN - the Inkling2 jobs of the one clean product on the job library (WP11; 29 Nov 2026, desk\inkling2\EXIT\joblib\one). ASD-STE100.
# Plan: FABLE-CONSOLIDATION-BUILD-PLAN.md 2.3 WP11, 3.3 jobs J2 (calib), J3 (rehearse), J4 (gate), J6 (onelane). Form: joblib/exit16/exit_conf.sh and
#   p1probe/p1_probe.sh (G0 refusals, dry plan, rp_leg, rehearse mode). Reuse row: the library (joblib.sh, all of it); the gate rows I8, T8, I2, B2 of
#   b139_verify.py of the box work folder wf29-one/b139 (the adapter one-ink in score.py reads them: IDENT, TOKSTEP, B2); the leg forms of exit_conf.sh rp_leg and
#   ink_b139_oc3.sh leg2 (ink_ms.py leg).
# MODE gate     J4 ink-gate-one-1: ref (v16 on the ref binary), unset (the product binary, v16 rows, no new switch), v17 (set v17), alias, dead row,
#               strict fault, S8 speed (4 ABBA blocks of 8K), N2 legs. THE JOB ONLY MEASURES: score.py (family one-ink) gives every row.
# MODE gate (JLN, night plan A4): + side C = the v18 candidate legs (v17 + V18ROWS) next to the old-fork blocks (C1 C2 a block: 8K blocks 1-2, 64K blocks 1-2, N2 block 1, N4 block 1)
#               and the lever legs lv-* (A = v17, B = A + one lever switch): SWAP N4 pair, LKT 8K ABBA + 64K pair, overlap 64K pair, TCMS N4 pair (only when LEV_TCMS_SW names the switch).
#               SCHED-LCP has no leg: FOLD-S1 found 0 rows saved on the real orders (SESSION-SYNC 29 Nov 20:59:29), so it is not decisive.
# MODE j7       ink-exit-j7-1 (framework section 13, architect 30 Nov 00:02): the exit job of the `strata` binary (STRATA_BIN, J7_BIN) on a GGUF target (J7_GGUF, ctx 16384). Blocks: 1 identity (every ONE switch unset: the reference
#               leg R on the old package, G1 and G2 on the product), 2 trace T1c (STRATA_ONE_TRACE_LEVEL 1, 2, 3 with STRATA_ONE_TRACE_LANE=3; consolidate\tracet1c\J-LEG.T1C.txt), 3 decode (L LBX, T LBXTC x2, U UQK x2: the coverage
#               rows of ink-b98gguf-1 and ink-b138uqk-2), 4 drafter (D = T + INK_DF2G + INK_TAP_VISITS: D1 D2), 5 lane (LEV_J7_LANE_SW, default STRATA_ONE_UQK=1 STRATA_ONE_LANE=auto STRATA_ONE_ROUTE=cpu; LANEPARTS is out of J7), 6 LOWBIT (LEV_J7_LOWBIT_SW, default STRATA_ONE_UQK=1 STRATA_ONE_LOWBIT=count:100). Gate rows of
#               batch98/ink_b98_gguf.sh: identity_off, repeat, class rows (UQK against LBXTC EQUAL), coverage rows (job rows: a count of the [ink-lbxtc], [ink-uqk], [ink-df2g] records in the .err of each leg). 17 legs at 8K: 850 s.
# MODE onelane2x ink-gate-onelane-2x (tail job K10): the 128K block of onelane2 only (reference leg + ABBA, 5 legs); family one-lane.
# MODE onelane  J6 ink-gate-onelane-1: STRATA_ONE_LANE=1 with route cpu at 8K and 64K: repeat x2, 4 threads against 11, class rows against route link,
#               a 64K ABBA block, the STATE route counts.
# MODE onelane2 J6 v2 ink-gate-onelane-2 (Mo, 29 Nov 18:5x; runs AFTER the one engine is built and gated): the spill test. Route cpu against route link in ABBA order
#               where experts spill to RAM: 64K N1, 128K N1, 32K N2, 32K N4, and an 8K pair (the light-spill control); one v16 reference leg at each point
#               (class rows) and the repeats of the ABBA blocks. The job only measures: score.py (family one-lane) gives the SPILL, PREDCPU and SPEED rows.
# MODE onelane2s  the smallest set that decides the prediction at N1: the 8K pair, the 64K reference leg and the 64K ABBA block (7 legs).
# MODE rehearse J3 ink-one-rehearse-1 (rule 20 c): one leg of each kind on the real binaries; then the scorer; rehearse.json + timeouts.env.
# MODE calib-pc | calib-pair-ink   J2: the probes of the PC (WP14 owns the probe tools: CALIB_TOOL probe KEY prints one number; a missing tool or a
#               missing number leaves the probe out of calib.json, and the scorer says NO VERDICT: no default value is written).
# PRECONDITION (Mo rule, BUILDER-UPDATES.md 4): a loaded box gives wrong values. G0 refuses unless jl_box_free says the box is free.
# INK_DRY=1: the plan and every refusal (NOTE lines); nothing runs; exit 0.
set -u
JOB=${1:?job name}; MODE=${2:?gate, gate8k, abba, j7, onelane, onelane2, onelane2s, onelane2x, rehearse, calib-pc or calib-pair-ink}; LIBPIN=${3:-}
DRY=${INK_DRY:-0}
JL_DIR=${JL_DIR:-/data/apps/inkling2/joblib}
. "$JL_DIR/joblib.sh" || { echo "REFUSED: no job library $JL_DIR/joblib.sh (exit 3)"; exit 3; }
HERE=$(cd "$(dirname "$0")" && pwd)
[ -f "$HERE/timeouts.env" ] && . "$HERE/timeouts.env"      # the rehearsal timeouts (stage_job.sh installs them); absent = the floors below

# ---- data of the job (no method below this block)
IN=${ONE_IN:-/data/apps/inkling2}; DL=${ONE_DL:-/data/apps/inkling2-REDACTED}
# SETS (STAGE-WA, 29 Nov): the queue line has no environment (qadd.py B1 form: timeout -k 60 T bash SCRIPT args), so the stage env SET_FILE and
#   REF_SET_FILE do not reach the run. sets.ink.env of this job folder (in the stage tar and its SHA256SUMS) gives the CANDIDATE set paths; the environment wins.
SETS_ENV=$HERE/sets.ink.env
[ -f "$SETS_ENV" ] && { SET_FILE=${SET_FILE:-$(sed -n 's/^SET_FILE=//p' "$SETS_ENV" | tr -d '\r' | head -1)}; REF_SET_FILE=${REF_SET_FILE:-$(sed -n 's/^REF_SET_FILE=//p' "$SETS_ENV" | tr -d '\r' | head -1)}; }
SET_FILE=${SET_FILE:-/share/claude-env/projects/portable-ai-drive/kg/adopted-set.inkling2.env}     # the set of record (v17 after its adoption)
REF_SET_FILE=${REF_SET_FILE:-$HERE/set-candidates/adopted-set.inkling2.v16.env}      # RULE 32 (30 Nov): the reference is the file of the tar, never a kg file of record
[ -r "$REF_SET_FILE" ] || { [ -r "$HERE/set-candidates/adopted-set.inkling2.v16.env" ] && REF_SET_FILE=$HERE/set-candidates/adopted-set.inkling2.v16.env; }      # fallback: the v16 file of the stage tar (mk_one.py copies the desk file, sha16 2c227030ddaed342 = REF_SHA16; the sha16 check decides)   # the v16 file of record kept for the reference legs [U: the box name]
EXP_VER=19; EXP_PKG=ink-one-v7v; SET_SHA16=d84f7ed10a38cd98                          # set v17 (BUILD-PLAN 3.2); mk_one.py writes the three values from the set file
REF_VER=16; REF_PKG=ink-b121stk-v1; REF_SHA16=2c227030ddaed342                      # REBASE-V16-CHECKLIST.md item 1
REFCANON="INK_E2=1,INK_E2_PIN=1,INK_E2_PROFILE=/data/apps/inkling2/e2/expert-profile-ik2mini.bin,INK_F32T=1,INK_HC2=1,INK_HC2D=1,INK_HC2DL=1,INK_HC2P=1,INK_MXG=1,INK_OT5=1,INK_Q8L=1,INK_SF4PD=1,INK_SKC=1,INK_DNTC=1,INK_DNTC_VERIFY=1,INK_HC2DL2=1,INK_DENSET=1,INK_KVT=1,INK_DPSSER=1,INK_RL1=1,INK_PFX=1,INK_Q8OCC=1,INK_DF2=1,INK_DF2_FILE=/data/apps/inkling2-REDACTED/dflash2/Inkling-2-Mini-DFlash2-mix.safetensors,INK_DF2_NO_DSPARK=1,INK_FREEMEM=1,INK_T1STAGE=1,INK_DF2MS=1,INK_DF2GV=1,INK_CTRL16=1,INK_VSPLIT=1,INK_DF2TC=1,INK_DF2BFTC=1,INK_MSF=1,INK_MSFE2=1,INK_MSF2=1,INK_TCATTN=1,INK_KVC1=1"
V17CANON="INK_CTRL16=1,INK_DENSET=1,INK_DF2=1,INK_DF2BFTC=1,INK_DF2GV=1,INK_DF2MS=1,INK_DF2TC=1,INK_DF2_FILE=/data/apps/inkling2-REDACTED/dflash2/Inkling-2-Mini-DFlash2-mix.safetensors,INK_DF2_NO_DSPARK=1,INK_DNTC=1,INK_DNTC_VERIFY=1,INK_DPSSER=1,INK_E2=1,INK_E2_PIN=1,INK_E2_PROFILE=/data/apps/inkling2/e2/expert-profile-ik2mini.bin,INK_F32T=1,INK_FREEMEM=1,INK_HC2=1,INK_HC2D=1,INK_HC2P=1,INK_KVC1=1,INK_KVT=1,INK_MSF2=1,INK_MSF=1,INK_MSFE2=1,INK_MXG=1,INK_OT5=1,INK_PFX=1,INK_Q8L=1,INK_Q8OCC=1,INK_RL1=1,INK_SF4PD=1,INK_SKC=1,INK_T1STAGE=1,INK_TCATTN=1,INK_VSPLIT=1,STRATA_ONE_DRAFTER=dflash2,STRATA_ONE_HUGE=allow4k,STRATA_ONE_LANE=auto,STRATA_ONE_PAIR=/data/apps/inkling2/pc/pair-msi-stealth16-a1vig-ink.txt,STRATA_ONE_PC=/data/apps/inkling2/pc/pc-msi-stealth16-a1vig.txt,STRATA_ONE_PFX=1,STRATA_ONE_PROFILE=/data/apps/inkling2/pc/one-profile.txt,STRATA_ONE_PXCW=0,STRATA_ONE_ROUTE=auto,STRATA_ONE_SCHED=forest,STRATA_ONE_STRICT=1,STRATA_ONE_T14=0,STRATA_ONE_TCMS=0,STRATA_ONE_TRACE=0"
# B-SIDE SETS of the J6 lane gate (N5c, 30 Nov; the exit block set files): v17 with the rows of LANE_ON and ROUTE_CPU (below) in place of its rows of the same name (one key, one place). A J4+ line names the set with the
#   5th word of the line (args[4], the set key; no word = set v17). The key gives the set file of set-candidates/, its sha16 and its canonical list: the checks of G0 (jl_need_set, SET_SHA16) are the same as for v17.
#   mk_one.py writes the two values below from the set file (as for V17CANON and SET_SHA16).
LANECPU_SET=lane-cpu; LANECPU_FILE=adopted-set.inkling2.v17.lane-cpu.env; LANECPU_SHA16=ce4ad6b5496b645b
LANECPUCANON="INK_E2=1,INK_E2_PIN=1,INK_E2_PROFILE=/data/apps/inkling2/e2/expert-profile-ik2mini.bin,INK_F32T=1,INK_HC2=1,INK_HC2D=1,INK_HC2P=1,INK_MXG=1,INK_OT5=1,INK_Q8L=1,INK_SF4PD=1,INK_SKC=1,INK_DNTC=1,INK_DNTC_VERIFY=1,INK_DENSET=1,INK_KVT=1,INK_DPSSER=1,INK_RL1=1,INK_PFX=1,INK_Q8OCC=1,INK_DF2=1,INK_DF2_FILE=/data/apps/inkling2-REDACTED/dflash2/Inkling-2-Mini-DFlash2-mix.safetensors,INK_DF2_NO_DSPARK=1,INK_FREEMEM=1,INK_T1STAGE=1,INK_DF2MS=1,INK_DF2GV=1,INK_CTRL16=1,INK_VSPLIT=1,INK_DF2TC=1,INK_DF2BFTC=1,INK_MSF=1,INK_MSFE2=1,INK_MSF2=1,INK_TCATTN=1,INK_KVC1=1,STRATA_ONE_HUGE=allow4k,STRATA_ONE_PROFILE=/data/apps/inkling2/pc/one-profile.txt,STRATA_ONE_PC=/data/apps/inkling2/pc/pc-msi-stealth16-a1vig.txt,STRATA_ONE_PAIR=/data/apps/inkling2/pc/pair-msi-stealth16-a1vig-ink.txt,STRATA_ONE_PFX=1,STRATA_ONE_DRAFTER=dflash2,STRATA_ONE_STRICT=1,STRATA_ONE_ROUTE=cpu,STRATA_ONE_SCHED=forest,STRATA_ONE_TRACE=0,STRATA_ONE_TCMS=0,STRATA_ONE_PXCW=0,STRATA_ONE_T14=0,STRATA_ONE_LANE=1"
ONE=$IN/build/$EXP_PKG/strata-inkling; REF=$IN/build/$REF_PKG/strata-inkling
SHA_ONE=$(sed -n 's/.*"binary_sha256": *"\([0-9a-f]*\)".*/\1/p' "$IN/build/$EXP_PKG/build-pass.json" 2> /dev/null | head -1); SHA_ONE=${SHA_ONE:-unread}
SHA_REF=$(sed -n 's/.*"binary_sha256": *"\([0-9a-f]*\)".*/\1/p' "$IN/build/$REF_PKG/build-pass.json" 2> /dev/null | head -1); SHA_REF=${SHA_REF:-unread}
EXP7_PKG=$EXP_PKG; ONE7=$IN/build/$EXP7_PKG/strata-inkling      # ink-lane-b1-1: the binary of the B legs (role v7): the package of the commit one/p1-foldall-ink7c (INK7C1: the route of an off-card expert is deterministic)
SHA_ONE7=$(sed -n 's/.*"binary_sha256": *"\([0-9a-f]*\)".*/\1/p' "$IN/build/$EXP7_PKG/build-pass.json" 2> /dev/null | head -1); SHA_ONE7=${SHA_ONE7:-unread}
PACK=$DL/Inkling-2-Mini-SQ-15.strata; PACK_SHA=2ea32eed533afba257e2cbee7b073dc2c3da80fe55d1d2d794779b5498e30737           # exit_conf.sh:39
RPL=$IN/stage2/ink_replay.py; SHA_RPL=60b44a9bcae19472a2b5ebf483661d13de6ae5710e74bc774f3e757e00886df7                    # exit_conf.sh:40
DRV=$IN/ms/ink_ms.py; DRVRUN=$HERE/ink_ms_run.py      # N2 fix (30 Nov): DRVRUN runs DRV and removes INK_REPLAY_DIR, INK_ENVLOG_SECS, INK_READS from the engine env (the strict rule of the engine refuses them)
SET8=$IN/replay/ink-rt8k-v1; SETL=$IN/replay/ink-long-v1; SETN2=$IN/replay/ink-v1
SHA_SETLM=d987906f1937e76188d6d13bdb64f125b7470688d2aacde1f4c4ee051a64ffd6                                                 # exit_conf.sh:43
# PINS (PREREQ-P1, 30 Nov): the queue line has no environment (qadd.py B1 form). pins.env of this job folder (in the stage tar and its SHA256SUMS) gives the manifest pins
#   (values: FABLE-EXEC sha256sum on the box, 30 Nov 00:29); the environment wins; no value = PINGEN = the G0 refusal.
PINS_ENV=$HERE/pins.env
pin_cfg() { local v=${!1:-}; [ -n "$v" ] || { [ -f "$PINS_ENV" ] && v=$(sed -n "s/^$1=//p" "$PINS_ENV" | tr -d '\r ' | head -1); }; printf '%s' "${v:-PINGEN}"; }
SHA_RT8KM=$(pin_cfg SHA_RT8KM)                                                                                              # pingen at the window (exit_conf.sh)
PC_FILE=${PC_FILE:-/data/apps/inkling2/pc/pc-msi-stealth16-a1vig.txt}                                                       # WP0 owns the place (engine/data/one/pc-<key>.txt); WP14 the content
ALIAS_OLD_SW=${ALIAS_OLD_SW:-}      # one old switch name of one-alias.txt (WP2 writes the rows; empty now = the alias leg is owed)
DEAD_SW="INK_HC2DL=1"               # a dead row of set v16 (BUILD-PLAN 3.2: the 2 dead rows leave the set): the engine must ignore it
STRICT_BAD_SW="STRATA_ONE_SEED_NO_READER=1"      # N5b3 (section 120): a ONE name that has NO reader in the product (test_rule11c_prod proves it): STRATA_ONE_STRICT=1 must stop with rc 2 and the rule line "[one-fault] STRATA_ONE_SEED_NO_READER: the set row has no reader" (core/one_state.hpp, the reader rule); the old row INK_PFX=0 stopped at the alias conflict with STRATA_ONE_PFX=1, not at the strict rule
SET128=$IN/replay/ink-ctx128-v1; SHA_SET128M=$(pin_cfg SHA_SET128M)                                                         # exit_conf.sh:41, :45 (pingen at the window)
MSN=2                                                                                                                      # sessions of ms_leg (N2 form of ink_b139_oc3.sh leg2); the onelane2 mode sets 2 and 4
V18ROWS="STRATA_ONE_KV_FIRST=2,STRATA_ONE_KV_SWAP=pinned,STRATA_ONE_DRAFTER_LKT=1"      # v18 candidate = v17 + these rows (night plan section 5); mk_one.py writes the value from one/set-candidates/adopted-set.inkling2.v18.env
LEV_SWAP="STRATA_ONE_KV_SWAP=pinned"; LEV_LKT="STRATA_ONE_DRAFTER_LKT=1"; LEV_OVL="STRATA_ONE_LANE_OVERLAP=1"   # the lever switches (GAP-SWAP HANDBACK, FOLD-D2 HANDBACK wp9c, wp6 one_lane.hpp:143)
# LEVER SLOTS (JLN2, 29 Nov, builder GAP-LEGS; Mo 22:1x: "Everything goes in and tested"). A lever leg is DATA: the table lev_table below. A slot with no value has no leg.
#   The queue line has no environment (qadd.py B1 form): levers.ink.env of this job folder (in the stage tar and its SHA256SUMS) gives the slot values; the environment wins; the word off = no leg.
#   A lever that is not stacked in the product binary has no key string in it: the leg gives NO DATA (a row), not a loss, and runs no card time (G0 form: grep of the key in the binary).
LEVERS_ENV=$HERE/levers.ink.env
lev_cfg() {   # lev_cfg NAME [DEFAULT]: the value of NAME from the environment, then from levers.ink.env, then DEFAULT; off = empty
  local v=${!1:-}
  [ -n "$v" ] || { [ -f "$LEVERS_ENV" ] && v=$(sed -n "s/^$1=//p" "$LEVERS_ENV" | tr -d '\r' | head -1); }
  v=${v:-${2:-}}; [ "$v" = off ] && v=""; printf '%s' "$v"
}
LEV_TCMS=$(lev_cfg LEV_TCMS_SW)                                          # GAP-TCMS (consolidate\gap\tcms): write STRATA_ONE_TCMS=1 in levers.ink.env or LEV_TCMS_SW: the N2 and N4 pairs run only then
LEV_SCHED=$(lev_cfg LEV_SCHED_SW STRATA_ONE_SCHED=lcp)                   # SCHED-LCP (consolidate\wp8 set-rows.wp8d.txt row 2): B = v17 with the pick lcp in place of forest; one key, one value (side_of drops the v17 row)
LEV_TREECOST=$(lev_cfg LEV_TREECOST_SW STRATA_ONE_TREE_COST=auto)        # TREE-COST (consolidate\gap\treecost\J4-LEG.TREECOST.txt); a slope in us a row a 1000 positions replaces auto when T-4 gives it
LEV_T14=$(lev_cfg LEV_T14_SW STRATA_ONE_T14=1)                           # T-14 trace (consolidate\gap\pxcw\J6-LEG.PXCW.txt): one traced 64K leg, no pair, no timed verdict
LEV_PXCW=$(lev_cfg LEV_PXCW_SW)                                          # STRATA_ONE_PXCW (J4 64K pair): in build; fill the value when it is stacked
LEV_ASYNC=$(lev_cfg LEV_ASYNC_SW)                                        # STRATA_ONE_ASYNC (J4 8K and 64K pairs): in build
LEV_LOWBIT=$(lev_cfg LEV_LOWBIT_SW)                                      # STRATA_ONE_LOWBIT (J4 8K and 64K pairs; the answers may differ: answer rows): in build
LEV_DOMAIN=$(lev_cfg LEV_DOMAIN_SW)                                      # the DOMAIN drafter file, for example STRATA_ONE_DRAFTER_FILE=PATH (J4 64K and 8K pairs): in build
LEV_CLKOFF_SM=$(lev_cfg LEV_CLKOFF_SM); LEV_CLKOFF_MEM=$(lev_cfg LEV_CLKOFF_MEM)   # CLKOFF (L5): the chosen offsets in MHz; both empty = no leg. Mo sets the offset (root): one_clkoff.sh prints the command
CLKOFF_WAIT_S=$(lev_cfg CLKOFF_WAIT_S 0)                                 # seconds a clkoff phase waits for Mo's sudo step; 0 = no wait (the leg gives NO DATA when the offset is not the wanted one)
export JL_CLKOFF_TOOL=$HERE/one_clkoff.sh
LEV_WAY2=$(lev_cfg LEV_WAY2 1)                                           # 1 = the shared block A X Y Y X A for the tier-1 levers of one point (architect section 25, 00:50, way 2): a SCREEN view of each lever; 0 = the old pairs
LEV_STATE_FORMS=$(lev_cfg LEV_STATE_FORMS "STRATA_ONE_LOWBIT STRATA_ONE_PXCW STRATA_ONE_KV_SWAP")      # job rule 5: a form that leaves state on the card or in a file never shares a block (the low-bit copy, the cache on the card, the pinned swap area)
LEV_ABBA_LIST=$(lev_cfg LEV_ABBA_LIST SCHED)                              # mode abba: the levers that get one full ABBA block, NAME or NAME:POINT, comma list (tool screen_next.py writes it from the SCREEN-GAIN / SCREEN-LOSS rows)
LEV_ANCHOR_ROLE=$(lev_cfg LEV_ANCHOR_ROLE v17)                          # mode abba, AB legs (N5e): the role of the A legs: v17 (default: the old form, A = v17) or ref (A = the old binary of the v16 reference)
LEV_ANCHOR_SW=$(lev_cfg LEV_ANCHOR_SW)                                  # the words of every A leg when the role is not v17 (for example STRATA_ONE_TRACE=0: the old binary gets no INK_TRACE=1 word)
LEV_SR19_N=$(lev_cfg LEV_SR19_N); [ -n "$LEV_SR19_N" ] && JL_SR19_N=$LEV_SR19_N   # SR 19 count: a leg OOM is a RESULT in the AB legs, the job goes on to the next leg (default 2 in a row stops the job)
LEV_AB1_SW=$(lev_cfg LEV_AB1_SW); LEV_AB2_SW=$(lev_cfg LEV_AB2_SW); LEV_AB3_SW=$(lev_cfg LEV_AB3_SW)   # the B-side words of the AB legs 1, 2, 3 (8K and 64K, metric task); empty = no leg
LEV_LEVER_ROLE=$(lev_cfg LEV_LEVER_ROLE); [ "$LEV_LEVER_ROLE" = v7 ] && LEV_HAVE_BIN=$ONE7      # ink-lane-b1-1: the role of the lever (B) legs: v7 = the binary of ink-one-v7; the key check of lev_have reads that binary
LEV_FIN=$(lev_cfg LEV_FIN); LEV_CPU_SW=$(lev_cfg LEV_CPU_SW)      # ink-final-dim-1: LEV_FIN=1 = the rows AB1 (one v7c leg a point, route auto), CPU (2 forced-cpu legs) and REF (one old leg, 128K)
INPL_WORD=${INPL_WORD:-/data/apps/one-engine/p1/results/inpl-probe-1/inpl.word}      # written by inpl-probe-1 (r_inpl,o_sync); read at RUN time, never at queue time
LEV_B1_INPL=$(lev_cfg LEV_B1_INPL)
if [ -z "$LEV_B1_INPL" ] && [ -r "$INPL_WORD" ]; then LEV_B1_INPL=$(head -1 "$INPL_WORD" | tr -d '\r "' | sed 's/^LEV_B1_INPL=//'); printf '%s\n' "$LEV_B1_INPL" | grep -Eq '^[0-9.eE+-]+,[0-9.eE+-]+$' || LEV_B1_INPL=""; fi
[ "$DRY" = 1 ] && [ -z "$LEV_B1_INPL" ] && LEV_B1_INPL=DRY-WORD-READ-AT-RUN-TIME      # ink-lane-b1-1: the pair row of the B legs (data): STRATA_ONE_PAIR_INPL = r_inpl,o_sync. STRATA_ONE_PAIR_LANE is NOT set here: no leg may set it (joblib.sh jl_pairlane_env_refuse, section 15 (a)); it is the row of the pair profile
[ -n "$LEV_AB1_SW" ] && [ -n "$LEV_B1_INPL" ] && LEV_AB1_SW="$LEV_AB1_SW STRATA_ONE_PAIR_INPL=$LEV_B1_INPL"
[ -n "$LEV_CPU_SW" ] && [ -n "$LEV_B1_INPL" ] && LEV_CPU_SW="$LEV_CPU_SW STRATA_ONE_PAIR_INPL=$LEV_B1_INPL"
LEV_DROP=$(lev_cfg LEV_DROP_SW)                                         # the ruling of the architect (FABLE-LEDGER): names or switch keys to remove from the lever tables; nothing else changes
LEV_TIER_MAX=$(lev_cfg LEV_TIER_MAX 2)                                   # 1 = the tier-1 legs only; 2 = tier 1 then tier 2 (the off switches)
LEV_OFFSW=$(lev_cfg LEV_OFFSW_SW on)
J7_PKG=${J7_PKG:-$(sed -n 's/^K16_J7_PKG=//p' "$HERE/levers.ink.env" 2> /dev/null | head -1 | tr -d "\r")}; J7_PKG=${J7_PKG:-strata-one-k16}; STRATA_BIN=${J7_BIN:-$IN/build/$J7_PKG/strata}; SHA_J7=$(sed -n 's/.*"binary_sha256": *"\([0-9a-f]*\)".*/\1/p' "$IN/build/$J7_PKG/build-pass.json" 2> /dev/null | head -1); J7_GGUF=${J7_GGUF:-/data/models/gguf/Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf}   # J7: the strata binary of the product and the GGUF of record (batch98: the GSQ-RCO IQ3_S file) [U: the box names]
J7_LANE=$(lev_cfg LEV_J7_LANE_SW "STRATA_ONE_UQK=1 STRATA_ONE_LANE=auto STRATA_ONE_ROUTE=cpu")      # J7 block 5 (architect 30 Nov 00:22, section 15 (c)): the lane on a GGUF IQ model; LANEPARTS is out of J7 (T-15 and J5)
J7_LOWBIT=$(lev_cfg LEV_J7_LOWBIT_SW "STRATA_ONE_UQK=1 STRATA_ONE_LOWBIT=count:100")                  # J7 block 6 (X9): LOWBIT with a real low-bit copy
GGUF_SW="INK_FAMILY=1 INK_E2_GGUF=1 INK_E2_TIERED=1"; J7_L="INK_LBX=1"; J7_T="INK_LBX=1 INK_LBX_TC=1"; J7_U="INK_LBX=1 INK_LBX_TC=1 INK_UQK=1"; J7_D="INK_LBX=1 INK_LBX_TC=1 INK_DF2G=1 INK_TAP_VISITS=5,23,41,48"   # the sides of ink_b98_gguf.sh                                     # B14 INK-OFFSW (consolidate\INVENTORY-ALL.md): the off switches with no leg, in groups (offsw.ink.tbl, the rule is in its head); off = no leg
LANE_ON="STRATA_ONE_LANE=1"; ROUTE_CPU="STRATA_ONE_ROUTE=cpu"; ROUTE_LINK="STRATA_ONE_ROUTE=link"     # [U] names: WP6 (core/one_lane.hpp) fixes them

# ---- K16 (FABLE-PLAN-2040.md 19.12 K16, 5 Dec 2026): the gate kit of the ONE engine on Inkling2. ASD-STE100.
#   New modes: k16gate (plan step 16), k16sba (scope B class A legs), k16sbb (scope B class B legs), k16j7 (exit check J7), k16aot (generated build against hand build),
#   k16q (quality arms after step 15: reference dump, OLD, ONE-BASE and the class B arms by --kld-eval; ruling (c); the card part, written and not run).
#   Every other mode of this script runs as in the parent (K16_GATE stays 0: no thermal gate, no k16 call). A shared script is never written over: this file is a new name.
K16_MODE=0; case "$MODE" in k16gate|k16sba|k16sbb|k16j7|k16aot|k16q|k16bis) K16_MODE=1 ;; esac
K16_GATE=$K16_MODE
K16_ORDER=$(lev_cfg K16_ORDER ab); K16_AOT_HAND=$(lev_cfg K16_AOT_HAND 1)
K16_PLAIN_PTS=$(lev_cfg K16_PLAIN_PTS "8k n2 n4 64k 128k"); K16_PLAIN_PTS=${K16_PLAIN_PTS//,/ }      # the points with a plain leg (ruling (c) check 3: plain key = lane key); empty = no plain leg, the check gives REPORT
K16Q_REFOFF=$(lev_cfg K16Q_REFOFF "INK_TCATTN INK_KVC1"); K16Q_CBX=$(lev_cfg K16Q_CBX "INK_TCATTN INK_KVC1"); K16Q_VOCAB=$(lev_cfg K16Q_VOCAB 200058); K16Q_MARGIN_GB=$(lev_cfg K16Q_MARGIN_GB 8)
K16Q_OLD_PKG=$(lev_cfg K16Q_OLD_PKG); QOLD=$IN/build/$K16Q_OLD_PKG/strata-inkling      # K16q2: the OLD and reference arms run the harness build of the old tree (old tree fa7c05b + the ink_main.cpp patch of Q1; unit Q2: x5/Q2/q2.data); the package name is DATA
SHA_QOLD=$(sed -n 's/.*"binary_sha256": *"\([0-9a-f]*\)".*/\1/p' "$IN/build/$K16Q_OLD_PKG/build-pass.json" 2> /dev/null | head -1); SHA_QOLD=${SHA_QOLD:-unread}
K16Q_CHUNK_CHK=$(lev_cfg K16Q_CHUNK_CHK)      # the chunk check at 8K (row form, stride 1): a chunk smaller than the number of ids (data row)
SHA_REFKEYS=$(pin_cfg SHA_REFKEYS); REFKEYS=$HERE/ref-keys.tsv      # the reference keys of the gate (DATA, ruling (c)); the scorer k16_summary.py reads the same file; the pin SHA_REFKEYS is in pins.env
K16_AOT_PKG=$(lev_cfg K16_AOT_PKG ink-one-k16aot); ONEAOT=$IN/build/$K16_AOT_PKG/strata-inkling
SHA_AOT=$(sed -n 's/.*"binary_sha256": *"\([0-9a-f]*\)".*/\1/p' "$IN/build/$K16_AOT_PKG/build-pass.json" 2> /dev/null | head -1); SHA_AOT=${SHA_AOT:-unread}
K16_CONTROL=$(lev_cfg K16_CONTROL)
SETL_CUT8=$IN/replay/ink-long-v1-cut8; SHA_CUT8M=7960885491be4949ec649a42e7861ace69befce920347ce470c1ed04bb44e47a      # box sha256sum 5 Dec 2026 (the pin of ink_cpurep3_job.sh:63)
GGUF_PLACE_SW="INK_FAMILY=1 INK_E2_TIERED=1"      # GGUF_SW without INK_E2_GGUF: the new switch STRATA_ONE_PLACE replaces that alias (LD2, SCOPE-B-LEVER-MAP section 2)
K16_INPL_W=""; [ -n "$LEV_B1_INPL" ] && [ "$LEV_B1_INPL" != in-pair-file ] && K16_INPL_W="STRATA_ONE_PAIR_INPL=$LEV_B1_INPL"      # in-pair-file = the pair rates are data of the pair file (plan U10f): no word
PF_TGATE=${PF_TGATE:-55}; PF_TGATE_MAX_S=$(lev_cfg K16_TGATE_MAX_S 180)      # THERMAL GATE (19.3 row 16: start at 55 C); the wait limit is data
SETCHK=$HERE/set_check_ms1.py
TMO_CUT8=$(jl_tmo CUT8 "$(lev_cfg LEV_TMO_CUT8 160)")      # the forced-cpu cut leg of ink-cpurep-3 ran 51-57 s; 3 times as in the other legs (8K: 55 s, limit 170 s)
k16_gate() {   # k16_gate LABEL DIR: wait for the card at or under PF_TGATE C; one line in DIR/gate.start and OUT/gates.tsv. REUSE: ink_one_job_pf1.sh:225-243 (pf_gate), no change but the name and the K16_GATE switch.
  [ "${K16_GATE:-0}" = 1 ] || return 0
  local lab=$1 d=$2 t0 t w=0 ok=0 line
  if [ "$DRY" = 1 ]; then echo "DRY  gate $lab: wait for temp <= $PF_TGATE C (max $PF_TGATE_MAX_S s), write $d/gate.start and OUT/gates.tsv"; return 0; fi
  mkdir -p "$d"; t0=$(date +%s)
  while :; do
    t=$(nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader,nounits 2> /dev/null | head -1 | tr -d ' ')
    if [ -n "$t" ] && [ "$t" -le "$PF_TGATE" ]; then ok=1; break; fi
    w=$(( $(date +%s) - t0 )); [ "$w" -ge "$PF_TGATE_MAX_S" ] && break
    sleep 5
  done
  w=$(( $(date +%s) - t0 ))
  line=$(nvidia-smi --query-gpu=temperature.gpu,clocks.sm,clocks_event_reasons.active,power.draw --format=csv,noheader 2> /dev/null | head -1 | tr -d ' ' | awk -F, '{printf "temp=%s sm=%s reasons=%s power=%s", $1, $2, $3, $4}')
  line="$line cooler=$(tr -d '\r\n ' < "$JL_COOLER" 2> /dev/null) gate_ok=$ok waited_s=$w limit=$PF_TGATE"
  echo "$line" > "$d/gate.start"; printf '%s\t%s\n' "$lab" "$line" >> "$OUT/gates.tsv"
  echo "$(date +%T) THERMAL GATE $lab: $line"
  [ "$ok" = 1 ] || jl_row "gate $lab" info "REPORT" "THERMAL GATE not met: the card stayed above $PF_TGATE C for $w s; the leg ran; the compare of its row is valid only inside the clock band of k16_summary.py"
  return 0
}
k16_slot() { local v; v=$(lev_cfg "K16_SLOT_$1"); printf '%s' "${v//@OUT@/${OUT:-/DRY-OUT}}"; }      # k16_slot NAME: the words of a scope B slot (levers.ink.env); empty = no leg
k16_bin() {   # k16_bin ROLE: the binary of a role (the key check of the words reads it)
  case "$1" in k16qold) echo "$QOLD" ;; k16one|k16plain) echo "$ONE" ;; k16aot) echo "$ONEAOT" ;; j7place|j7) echo "$STRATA_BIN" ;; *) echo "$REF" ;; esac
}
k16_plan() {   # k16_plan: the leg rows of the mode: LABEL|KIND|ROLE|POINT|SLOTS|GROUP|CLASS. ONE source: the runner, mode.json and OUT/k16-plan.tsv read it.
  local pt
  case "$MODE" in
    k16gate)   # 19.4 step 16 (+ plain legs, ruling (c) check 3): 4 forced-cpu legs (cut8, probe unset) first, then 8K, N2, N4, 64K, 128K. ab: one old and one new leg (64K: the new leg only; 128K: one old, two new = "route auto two times"). abba: A B B A.
      for n in 1 2 3 4; do echo "cpu-64k-B$n|lever|k16one|cut8|CPU|CPU|A"; done      # step 14 text: 4 forced-cpu 64K legs
      for pt in 8k n2 n4 64k 128k; do
        if [ "$K16_ORDER" = abba ]; then
          echo "$pt-A1|anchor|ref|$pt|-|P|-"; echo "$pt-B1|lever|k16one|$pt|-|P|A"; echo "$pt-B2|lever|k16one|$pt|-|P|A"; echo "$pt-A2|anchor|ref|$pt|-|P|-"
        else
          [ "$pt" = 64k ] || echo "$pt-A1|anchor|ref|$pt|-|P|-"
          echo "$pt-B1|lever|k16one|$pt|-|P|A"
          [ "$pt" = 128k ] && echo "$pt-B2|lever|k16one|$pt|-|P|A"
        fi
      done
      for pt in $K16_PLAIN_PTS; do echo "plain-$pt|lever|k16plain|$pt|L0|PL|A"; done ;;      # ruling (c) key check 3: plain key = lane key in each dimension. Role k16plain = the one build with the WHOLE set and only 2 rows changed, STRATA_ONE_LANE=0 and STRATA_ONE_ROUTE=off (slot L0; FABLE-RULING-REGR-5DEC.md section 3: the old form with every STRATA_ONE_* unset removed the profile, PC and pair rows and ran out of card memory). Group PL: no speed row.
    k16bis) # unit B10-K, REGR ruling section 25 item 4: the BISECT point of ONE package: N2 legs of the gate form n2-B1 (B role = the one build of the package, set rows ROUTE=auto LANE=auto, trace on), up to 12 legs; the stop rule runs after each leg (b10_after_leg).
      for n in 1 2 3 4 5 6 7 8 9 10 11 12; do echo "n2-B$n|lever|k16one|n2|-|BIS|R"; done ;;
    k16sba)    # 19.12.5 class A legs: UB-T1 + UB-T2 group (64K, 128K), UB-T3 fill and restore (8K), UB-T9 (8K), UB-RF (N2, N4). The control = the one-build leg of the gate job (K16_CONTROL) or the record.
      # A3 ruling (x5/A3/FABLE-RULING.md:26-27, :37): STRATA_ONE_GRAPH_HOST=1 against unset, class A identity FIRST, one pair for each applicable Inkling2 dimension (8K, N2, N4, 64K, 128K).
      # The 64K pool pair (grp GHP) runs the elastic pool in both legs: a slab demote or promote happens inside the leg, so the key shows if a graph replays over a slab write. Both legs of a pair have the same other words.
      if [ -n "$(k16_slot GRAPHHOST)" ]; then      # no slot value = no pair (an A leg with no partner costs card time and decides nothing)
        for pt in 8k n2 n4 64k 128k; do echo "gh-$pt-A|anchor|k16one|$pt|-|GH|A"; echo "gh-$pt-B|lever|k16one|$pt|GRAPHHOST|GH|A"; done
        echo "ghp-64k-A|anchor|k16one|64k|POOL,GUARD|GHP|A"; echo "ghp-64k-B|lever|k16one|64k|POOL,GUARD,GRAPHHOST|GHP|A"
      fi
      echo "pool-64k-B1|lever|k16one|64k|POOL,GUARD|T12|A"; echo "pool-128k-B1|lever|k16one|128k|POOL,GUARD|T12|A"
      echo "t3-8k-fill|lever|k16one|8k|DISK|T3|A"; echo "t3-8k-restore|lever|k16one|8k|DISK|T3|A"
      echo "t9-8k-B1|lever|k16one|8k|KVSWAP|T9|A"
      echo "rf-n2-B1|lever|k16one|n2|RF|RF|A"; echo "rf-n4-B1|lever|k16one|n4|RF|RF|A" ;;
    k16sbb)    # 19.12.5 class B legs: UB-T4 (64K, 128K), UB-T6 and UB-T7 (form of ink-pfattn-1: 8K, 64K, 128K, N2, N4), UB-T8 (64K, 128K). Class B test (1): the key repeats in two legs: a second 128K leg each.
      echo "t4-64k-B1|lever|k16one|64k|T4|T4|B"; echo "t4-128k-B1|lever|k16one|128k|T4|T4|B"; echo "t4-128k-B2|lever|k16one|128k|T4|T4|B"
      for pt in 8k 64k 128k n2 n4; do echo "t6-$pt-B1|lever|k16one|$pt|T6|T6|B"; [ "$pt" = 128k ] && echo "t6-$pt-B2|lever|k16one|$pt|T6|T6|B"; done
      for pt in 8k 64k 128k n2 n4; do echo "t7-$pt-B1|lever|k16one|$pt|T7|T7|B"; [ "$pt" = 128k ] && echo "t7-$pt-B2|lever|k16one|$pt|T7|T7|B"; done
      echo "t8-64k-B1|lever|k16one|64k|T8|T8|B"; echo "t8-128k-B1|lever|k16one|128k|T8|T8|B"; echo "t8-128k-B2|lever|k16one|128k|T8|T8|B" ;;
    k16q)      # K16q2 (FABLE-RULING-K16Q-5DEC.md sections 2 and 3): 17 legs. FIRST the P0 identity leg (qp0-8k: the harness build of the old tree at 8K must give the old key 97f08fed1e1079f7 of ref-keys.tsv; else the OLD arm is VOID and the job stops). Then at each point 8K, 64K, 128K: the FP16 reference dump (qref: harness build, v16 words minus the class B rows, --kv fp16), OLD (qold: harness build, set v16), ONE-BASE (qone: one build, class B rows off) and one arm for each class B slot with a value. 8K = the full form (no flag); 64K and 128K = the row form (stride and chunk are data rows of levers.ink.env). The chunk check qchk-8k (row form, stride 1, chunk smaller than n) must give the Mean KLD of qold-8k (difference <= 1e-6); else the 64K and 128K rows are VOID.
      echo "qp0-8k|anchor|k16qold|8k|-|QP0|-"
      for pt in 8k 64k 128k; do
        echo "qref-$pt|other|k16qold|$pt|REFOFF|Q$pt|-"; echo "qold-$pt|other|k16qold|$pt|-|Q$pt|-"; echo "qone-$pt|other|k16one|$pt|BASE|Q$pt|-"
        for s in T4 T6 T7 T8; do [ -n "$(k16_slot $s)" ] && echo "qb-$s-$pt|other|k16one|$pt|BASE,$s|Q$pt|B"; done
        [ "$pt" = 8k ] && echo "qchk-8k|other|k16qold|8k|-|Q8k|-"
      done ;;
    k16j7)     # exit check J7 (LD3): one GGUF load, 8K and 64K with place on; R = the old binary on the GGUF at 8K (the identity leg of mode j7)
      [ -z "$(k16_slot J7PLACE)" ] || { echo "j7k-R|anchor|j7ref|8kg|-|J7|A"; echo "j7k-8k-B1|lever|j7place|8kg|J7PLACE|J7|A"; echo "j7k-64k-B1|lever|j7place|64kg|J7PLACE|J7|A"; } ;;
    k16aot)    # 19.12.5 AOT compare (Inkling2): generated build G against hand build H of the same commit at 8K, N2, 64K, 128K; AOT2 graph pair (64K, 128K) on the generated build
      for pt in 8k n2 64k 128k; do
        [ "$K16_AOT_HAND" = 1 ] && echo "aot-$pt-H|anchor|k16one|$pt|-|AOT|A"
        echo "aot-$pt-G|lever|k16aot|$pt|-|AOT|A"
      done
      [ -z "$(k16_slot AOTGRAPH)" ] || for pt in 64k 128k; do echo "aot2-$pt-A|anchor|k16aot|$pt|-|AOT2|A"; echo "aot2-$pt-B|lever|k16aot|$pt|AOTGRAPH|AOT2|A"; done ;;      # no slot value = no pair (an A leg with no partner costs card time and decides nothing)
  esac
}
k16_set_check_all() {   # k16_set_check_all [TAG]: SET CHECK of the side of each distinct leg against its set file (v16 for the old binary, the K16 set for the one and the generated build). Form: pf1.sh:660-680 (set_check_side). TAG AFTER = the same check again at the end of the job (files and sides read again).
  local tag=${1:-G0} lab kind role pt slots grp cls words s w ctx sd k keep pat tmpf sf seen=" " key flags
  while IFS="|" read -r -u 9 lab kind role pt slots grp cls; do
    [ -n "$lab" ] || continue
    case "$role" in j7ref|j7place) continue ;; esac      # the j7 side = the INK_ rows of the set + the GGUF words (mode j7 form): no whole-set compare
    words=""; flags=""; for s in ${slots//,/ }; do case "$s" in -) ;; CPU) words="$words STRATA_ONE_LANE=1 STRATA_ONE_ROUTE=cpu" ;; BASE|REFOFF) flags="$flags $s" ;; *) w=$(k16_slot "$s"); [ -n "$w" ] && words="$words $w" ;; esac; done
    words=${words# }
    case "$pt" in 8k|n2|n4) ctx=32768 ;; 64k|cut8) ctx=65536 ;; 128k) ctx=131072 ;; *) continue ;; esac
    key="$role|$words|$ctx|$flags"; case "$seen" in *" $key "*) continue ;; esac; seen="$seen$key "
    pat="^(STRATA_ONE_TRACE|INK_TRACE|STRATA_ONE_PAIR_INPL"; for w in $words $K16_INPL_W; do pat="$pat|${w%%=*}"; done
    # plain (L0 form): the 2 changed rows are in $words, so the pattern above drops them from the set text; every other row stays
    case "$flags" in *BASE*) for w in $(k16q_cbkeys); do pat="$pat|$w"; done ;; esac      # k16q: the class B rows are off in the ONE-BASE side and in its set text
    case "$flags" in *REFOFF*) for w in $K16Q_REFOFF; do pat="$pat|$w"; done ;; esac      # k16q: the reference side has no class B row of v16
    pat="$pat)="
    sf=$SET_FILE; case "$role" in ref|k16qold) sf=$REF_SET_FILE ;; esac
    ex=""; case "$role" in ref|k16qold) ex="STRATA_ONE_TRACE=0" ;; esac
    sd=$(side_of "$role" "$ctx" $ex $words)
    keep=""; for k in $sd; do case "$k" in BIN=*|PACK=*|--max-context|"$ctx") ;; *=*) printf '%s\n' "$k" | grep -q -E "$pat" || keep="$keep,$k" ;; esac; done
    tmpf=$(mktemp); grep -v -E "$pat" "$sf" > "$tmpf"
    "$JL_PYTHON" -I -B "$SETCHK" "$tag-$role-${pt}${words:+-}${words%% *}" "$tmpf" "${keep#,}" || { rm -f "$tmpf"; jl_refuse "SET CHECK $tag $lab: the side of the $role leg differs from $sf in more than the intended diffs: no timed leg runs"; }
    rm -f "$tmpf"
  done 9< <(k16_plan)
}
k16_lane() {   # k16_lane LAB DIR: the lane facts of a one-engine leg: jobs_gu, jobs_dn, route n_cpu, key -> OUT/lane.tsv (the scorer of K16 reads it). Form: lane_say (the extraction lines are the same).
  local lab=$1 d=$2 tx st gu dn rt cpu ln key
  tx=$(grep -rahE '\[one-lane\] STATE|\[one-core\] STATE' "$d" 2> /dev/null)
  st=$(printf '%s\n' "$tx" | grep -a '\[one-lane\] STATE' | grep -a '"why":"exit"' | tail -1)
  gu=$(printf '%s' "$st" | sed -n 's/.*"jobs_gu":\([0-9]*\).*/\1/p'); dn=$(printf '%s' "$st" | sed -n 's/.*"jobs_dn":\([0-9]*\).*/\1/p')
  rt=$(printf '%s\n' "$tx" | grep -a '\[one-core\] STATE' | tail -1 | sed -n 's/.*"route": *\({[^}]*}\).*/\1/p')
  cpu=$(printf '%s' "$rt" | sed -n 's/.*"cpu": *\([0-9]*\).*/\1/p')
  ln=$(grep -aE '^[^ ]+: (PASS|FAIL) \|' "$d/leg.log" 2> /dev/null | tail -1); key=$(printf '%s' "$ln" | sed -n 's/.*| answers \([0-9a-f]\{16\}\).*/\1/p')
  printf '%s\t%s\t%s\t%s\t%s\n' "$lab" "${gu:-0}" "${dn:-0}" "${cpu:-na}" "${key:-none}" >> "$OUT/lane.tsv"
  echo "$(date +%T) K16LANE $lab: jobs_gu ${gu:-none} jobs_dn ${dn:-none} route ${rt:-none} (n_cpu ${cpu:-none}) key ${key:-none}"
}
k16_leg() {   # k16_leg LAB KIND ROLE PT EXTRA: one leg on the right set and context (the points of lev_leg, + cut8 = the forced-cpu cut of ink-cpurep-3, 8kg and 64kg = the GGUF legs of J7)
  local lab=$1 kind=$2 role=$3 pt=$4 ex=${5:-}
  LEG_PT=$pt
  case "$pt" in
    8k) rp_leg "$lab" "$kind" "$role" "$SET8" measure 32768 "$TMO_8K" ${ex:+"$ex"} ;;
    64k) rp_leg "$lab" "$kind" "$role" "$SETL" measure 65536 "$TMO_64K" ${ex:+"$ex"} ;;
    128k) rp_leg "$lab" "$kind" "$role" "$SET128" measure 131072 "$TMO_128K" ${ex:+"$ex"} ;;
    cut8) rp_leg "$lab" "$kind" "$role" "$SETL_CUT8" measure 65536 "$TMO_CUT8" ${ex:+"$ex"} ;;
    8kg) rp_leg "$lab" "$kind" "$role" "$SET8" measure 16384 "$TMO_8K" ${ex:+"$ex"} ;;
    64kg) rp_leg "$lab" "$kind" "$role" "$SETL" measure 65536 "$TMO_64K" ${ex:+"$ex"} ;;
    n2|n4) MSN=${pt#n} ms_leg "$lab" "$kind" "$role" "$([ "$pt" = n4 ] && echo "$TMO_N4" || echo "$TMO_N2")" ${ex:+"$ex"} ;;
    *) jl_refuse "k16 point [$pt]" ;;
  esac
}
k16_key() { grep -aE '^[^ ]+: (PASS|FAIL) \|' "$OUT/legs/$1/leg.log" 2> /dev/null | tail -1 | sed -n 's/.*| answers \([0-9a-f]\{16\}\).*/\1/p'; }
k16q_cbkeys() {   # the keys of the class B rows (slots T4 T6 T7 T8 and K16Q_CBX): the ONE-BASE arm has none of them
  local s w; for s in T4 T6 T7 T8; do for w in $(k16_slot "$s"); do printf '%s\n' "${w%%=*}"; done; done; for w in $K16Q_CBX; do printf '%s\n' "${w%%=*}"; done
}
k16q_wordkey_in() {   # k16q_wordkey_in WORD KEY...: 0 if the key of WORD is in the list
  local w=${1%%=*}; shift; local k; for k in "$@"; do [ "$k" = "$w" ] && return 0; done; return 1
}
k16q_rows() {   # k16q_rows N TAIL STRIDE: the number of scored rows of the row form (the rule of q1_kld_rows in ink_main.cpp: the last min(TAIL, N-1) positions, every STRIDE-th one; TAIL empty = the whole document)
  local len=$(( $1 - 1 )); [ -n "$2" ] && [ "$2" -lt "$len" ] && len=$2
  echo $(( (len + $3 - 1) / $3 ))
}
k16q_form() {   # k16q_form PT: sets Q_TAIL, Q_STRIDE, Q_CHUNK from the data rows of the point (levers.ink.env K16Q_TAIL_, K16Q_STRIDE_, K16Q_CHUNK_ + 8K 64K 128K). Empty = no flag = the parent form (8K).
  local u; u=$(printf '%s' "$1" | tr a-z A-Z)
  Q_TAIL=$(lev_cfg "K16Q_TAIL_$u"); Q_STRIDE=$(lev_cfg "K16Q_STRIDE_$u"); Q_CHUNK=$(lev_cfg "K16Q_CHUNK_$u")
}
K16Q_PKGD=$IN/build/$EXP_PKG      # the package folder of the one build (p12: one-profile.txt, pair-msi-stealth16-a1vig-ink.txt and DATA.sha256 stand beside the binary; REGR ruling section 13 items 3-4)
k16q_armcls() {   # k16q_armcls LABEL: the arm class of a quality leg, by its label: REF (qref-*), OLD (qold-*, qp0-*, qchk-*), ONE (qone-*, qb-*)
  case "$1" in qref-*) echo REF ;; qold-*|qp0-*|qchk-*) echo OLD ;; qone-*|qb-*) echo ONE ;; *) echo "?" ;; esac
}
k16q_arm_verify() {   # k16q_arm_verify LAB ROLE WORD...: ARM TABLE check (REGR ruling section 21 item 2). The row K16Q_ARM_<class> of levers.ink.env = ROLE|PROFILE|PAIR|STRATA_ONE words (none or pkg or set).
  #   REF and OLD arms: the old harness build, NO STRATA_ONE_PROFILE, NO STRATA_ONE_PAIR, NO STRATA_ONE_* word. ONE arms: the one build, STRATA_ONE_PROFILE and STRATA_ONE_PAIR on the PACKAGE path ($K16Q_PKGD), and the STRATA_ONE_* words of the set.
  #   A leg whose environment does not match its row is refused (exit 3) before any timed leg.
  local lab=$1 role=$2 cls row r_role r_prof r_pair r_str w nstr=0 prof="" pair="" bad=""; shift 2
  cls=$(k16q_armcls "$lab"); [ "$cls" != "?" ] || jl_refuse "ARM $lab: the label has no arm class (qref-, qold-, qp0-, qchk-, qone-, qb-)"
  row=$(lev_cfg "K16Q_ARM_$cls"); [ -n "$row" ] || jl_refuse "ARM $lab: levers.ink.env has no row K16Q_ARM_$cls"
  IFS='|' read -r r_role r_prof r_pair r_str <<< "$row"
  [ "$role" = "$r_role" ] || jl_refuse "ARM $lab ($cls): the role of the leg is $role, its row [$row] says $r_role"
  for w in "$@"; do
    case "$w" in STRATA_ONE_PROFILE=*) prof=${w#*=} ;; STRATA_ONE_PAIR=*) pair=${w#*=} ;; esac
    case "$w" in STRATA_ONE_*) nstr=$((nstr + 1)) ;; esac
  done
  case "$r_prof" in none) [ -z "$prof" ] || bad="$bad STRATA_ONE_PROFILE=$prof (row: none);" ;; pkg) [ "$prof" = "$K16Q_PKGD/one-profile.txt" ] || bad="$bad STRATA_ONE_PROFILE=${prof:-unset} (row: $K16Q_PKGD/one-profile.txt);" ;; *) jl_refuse "ARM row K16Q_ARM_$cls: the profile column [$r_prof] is none or pkg" ;; esac
  case "$r_pair" in none) [ -z "$pair" ] || bad="$bad STRATA_ONE_PAIR=$pair (row: none);" ;; pkg) [ "$pair" = "$K16Q_PKGD/pair-msi-stealth16-a1vig-ink.txt" ] || bad="$bad STRATA_ONE_PAIR=${pair:-unset} (row: $K16Q_PKGD/pair-msi-stealth16-a1vig-ink.txt);" ;; *) jl_refuse "ARM row K16Q_ARM_$cls: the pair column [$r_pair] is none or pkg" ;; esac
  case "$r_str" in none) [ "$nstr" = 0 ] || bad="$bad $nstr STRATA_ONE_* words (row: none);" ;; set) [ "$nstr" -gt 0 ] || bad="$bad no STRATA_ONE_* word (row: set);" ;; *) jl_refuse "ARM row K16Q_ARM_$cls: the words column [$r_str] is none or set" ;; esac
  [ -z "$bad" ] || jl_refuse "ARM $lab ($cls): the environment does not match its row [$row]:$bad no timed leg runs"
  if [ "${K16Q_G0ONLY:-0}" = 1 ]; then echo "$([ "$DRY" = 1 ] && echo 'DRY  ' || date +%T) ARM $lab ($cls, row [$row]): role $role, STRATA_ONE_PROFILE=${prof:-unset}, STRATA_ONE_PAIR=${pair:-unset}, $nstr STRATA_ONE_* words: matches"; fi
}
k16q_arm_g0() {   # k16q_arm_g0: the ARM check of every leg of the plan at G0 (no card time). A p12 package needs DATA.sha256 beside the binary (REGR ruling section 13 item 4).
  local lab kind role pt slots grp cls words s w ctx miss
  if [ "$DRY" != 1 ] && grep -q "|k16one|" <<< "$(k16_plan)"; then
    [ -f "$K16Q_PKGD/DATA.sha256" ] && ( cd "$K16Q_PKGD" && sha256sum -c --quiet DATA.sha256 ) > /dev/null 2>&1 || jl_refuse "ARM: $K16Q_PKGD has no DATA.sha256 or it does not match (the package of the one build must be installed with p12: profile and pair on the package path)"
  fi
  K16Q_G0ONLY=1
  while IFS="|" read -r -u 9 lab kind role pt slots grp cls; do
    [ -n "$lab" ] || continue
    case "$kind" in owed) continue ;; esac
    words=""; miss=""
    for s in ${slots//,/ }; do case "$s" in -|BASE|REFOFF) ;; *) w=$(k16_slot "$s"); if [ -z "$w" ]; then miss=1; else words="$words $w"; fi ;; esac; done
    [ -z "$miss" ] || continue      # a leg with no slot value does not run (NO DATA row in k16_run)
    case "$lab" in
      qp0-*) case "$pt" in 8k) ctx=32768 ;; 64k) ctx=65536 ;; *) ctx=131072 ;; esac
             k16q_arm_verify "$lab" "$role" $(side_of "$role" "$ctx" | tr ' ' '\n' | grep '=' | grep -v -e '^BIN=' -e '^PACK=') ;;
      *) k16q_leg "$lab" "$kind" "$role" "$pt" "$slots" "${words# }" ;;
    esac
  done 9< <(k16_plan)
  K16Q_G0ONLY=0
}
k16q_resolve_stop() {   # k16q_resolve_stop LAB: the FIRST one-build leg must print the [one-params] RESOLVE line with family loop-moe (REGR ruling section 20 item 4, section 21 item 2); "unknown" or no line = the job stops
  local lab=$1 f=$OUT/qlegs/$1/leg.log fam
  [ "${K16Q_RES_DONE:-0}" = 1 ] && return 0; K16Q_RES_DONE=1
  fam=$(grep -a '\[one-params\].*"tp":"RESOLVE"' "$f" 2> /dev/null | tail -1 | sed -n 's/.*"family":"\([^"]*\)".*/\1/p')
  echo "$(date +%T) K16Q RESOLVE $lab: family ${fam:-none}"
  [ "$fam" = loop-moe ] || { jl_row "k16q resolve" fault "NO VERDICT" "the first one-build leg $lab printed family [${fam:-no RESOLVE line}], not loop-moe: the profile did not apply (hub not run, or the profile has no row for the model): this job stops (REGR ruling sections 20 item 4 and 21 item 2)"; k16_finish; jl_finish; }
}
k16q_side() {   # k16q_side ROLE CTX WORDS [DROPKEY...]: sets Q_BIN, Q_PACK and the array Q_EV (the env words of the side, without the class B keys in DROPKEY, then WORDS)
  local role=$1 ctx=$2 words=$3 sd w skip=0; shift 3
  Q_BIN=""; Q_PACK=""; Q_EV=()
  sd=$(side_of "$role" "$ctx")
  for w in $sd; do
    case "$w" in BIN=*) Q_BIN=${w#BIN=} ;; PACK=*) Q_PACK=${w#PACK=} ;; --max-context) skip=1 ;; *=*) [ "$skip" = 1 ] && continue; [ $# -gt 0 ] && k16q_wordkey_in "$w" "$@" && continue; Q_EV+=("$w") ;; *) [ "$skip" = 1 ] && skip=0 ;; esac
  done
  for w in $words; do Q_EV+=("$w"); done
  if [ "$role" = k16one ]; then      # ARM row ONE (REGR ruling section 21 item 2): the profile and the pair of the arm are the files of the PACKAGE folder, not the box pc files of the set
    local ac rowv rp rpr n=() x; ac=$(k16q_armcls "${K16Q_LAB:-qone-8k}"); rowv=$(lev_cfg "K16Q_ARM_$ac"); IFS='|' read -r _ rp rpr _ <<< "$rowv"
    for x in "${Q_EV[@]}"; do case "$x" in STRATA_ONE_PROFILE=*) [ "$rp" = pkg ] && continue ;; STRATA_ONE_PAIR=*) [ "$rpr" = pkg ] && continue ;; esac; n+=("$x"); done
    [ "$rp" = pkg ] && n+=("STRATA_ONE_PROFILE=$K16Q_PKGD/one-profile.txt"); [ "$rpr" = pkg ] && n+=("STRATA_ONE_PAIR=$K16Q_PKGD/pair-msi-stealth16-a1vig-ink.txt")
    Q_EV=("${n[@]}")
  fi
}
k16q_p0() {   # k16q_p0 LAB KIND ROLE PT: the P0 identity leg (K16q2, ruling section 3). The harness build of the old tree at 8K, the plain leg form of the gate (role ref words, replay ink-rt8k-v1), must give the old key of ref-keys.tsv (inkling2 8K old rt8k). Else the OLD arm is VOID and the job stops (NO VERDICT, exit 5): no leg of the quality arms runs.
  local lab=$1 kind=$2 role=$3 pt=$4 want got
  want=$(awk -F'\t' '$1=="inkling2" && $2=="8K" && $6=="old" && $7=="rt8k" {print $3}' "$REFKEYS" | head -1)
  [ -n "$want" ] || jl_refuse "ref-keys.tsv has no row inkling2 8K old rt8k: the P0 identity leg has no key to meet"
  if [ "$DRY" = 1 ]; then
    echo "DRY  k16q $lab (P0 identity): the answers key of the leg must equal $want (ref-keys.tsv, binary old, 8K); else the OLD arm is VOID and the job stops (no card time for the other legs)"
    k16_leg "$lab" "$kind" "$role" "$pt" ""; return 0
  fi
  k16_leg "$lab" "$kind" "$role" "$pt" ""
  got=$(k16_key "$lab")
  echo "$(date +%T) K16Q P0 $lab: key ${got:-none}, needed $want"
  if [ "$got" != "$want" ]; then
    jl_row "k16q p0" fault "NO VERDICT" "P0 identity FAILED: the answers key of $lab is ${got:-none}, ref-keys.tsv needs $want: the OLD arm is VOID (the harness build of the old tree does not give the answers of the old binary); the job stops; no quality leg ran; go back to the architect (ruling section 3)"
    k16_finish; jl_finish
  fi
  jl_row "k16q p0" info "REPORT" "P0 identity PASS: key $got = the old key of ref-keys.tsv (8K, binary old)"
  return 0
}
k16q_chk_stop() {   # K16q2 review fix (STANDING-RULES rule 19): after the leg qchk-8k the chunk check is decided. A chunk check that fails or has no data makes the 64K and 128K rows VOID, so the job stops here: no card time for the 10 long legs. Same form as the P0 stop.
  local o rc; o=$("$JL_PYTHON" -I -B "$HERE/k16q_summary.py" --chk "$OUT" 2>&1); rc=$?
  echo "$(date +%T) K16Q chunk check rc $rc: $o"
  if [ "$rc" != 0 ]; then
    jl_row "k16q chk" fault "NO VERDICT" "chunk check at 8K did not pass ($o): the 64K and 128K rows are VOID; the job stops; no 64K or 128K leg ran; go back to the architect (ruling section 3)"
    k16_finish; jl_finish
  fi
  return 0
}
k16q_leg() {   # k16q_leg LAB KIND ROLE PT SLOTS WORDS: one quality leg. Logs go to OUT/qlegs/LAB (not OUT/legs/LAB, which score.py one_rows_for reads as ink_replay.py legs).
  #   Mode by label: qref-* = --dump-ref (1 logit array); qchk-* = the chunk check (dump in the row form, stride 1, then --kld-eval, in ONE leg); other = --kld-eval (2 logit arrays).
  #   The ids go through --prompt-ids @FILE (no argument limit). 64K and 128K use the row form (--kld-stride, --kld-chunk: data rows); 8K = the full form with no flag (the parent path).
  local lab=$1 kind=$2 role=$3 pt=$4 slots=$5 words=$6 d=${OUT:-/DRY-OUT}/qlegs/$1 ctx tmo n src ids refbin mode=eval need avail mult rows V=${K16Q_VOCAB:-200058} sk dkeys="" ekeys="" dfl="" efl="" dcmd=() ecmd=() cmd=() bin=""
  case "$pt" in 8k) ctx=32768 ;; 64k) ctx=65536 ;; 128k) ctx=131072 ;; *) jl_refuse "k16q point [$pt]" ;; esac
  K16Q_LAB=$lab
  case "$lab" in qref-*) mode=dump ;; qchk-*) mode=chk ;; esac
  case "$pt" in 8k) n=$(lev_cfg K16Q_N_8K 8000); src=$(lev_cfg K16Q_SRC_8K); tmo=$(lev_cfg K16Q_TMO_8K 600) ;; 64k) n=$(lev_cfg K16Q_N_64K 63975); src=$(lev_cfg K16Q_SRC_64K); tmo=$(lev_cfg K16Q_TMO_64K 1800) ;; 128k) n=$(lev_cfg K16Q_N_128K 130000); src=$(lev_cfg K16Q_SRC_128K); tmo=$(lev_cfg K16Q_TMO_128K 3600) ;; esac
  ids=$OUT/ids.$pt.txt; refbin=$OUT/ref.$pt.bin
  k16q_form "$pt"
  [ "$mode" = chk ] && { Q_TAIL=""; Q_STRIDE=1; Q_CHUNK=$K16Q_CHUNK_CHK; refbin=$OUT/refchk.$pt.bin; }
  # the class B keys out of the ONE-BASE side (eval) and the v16 class B keys out of the reference side (dump); the slot words (class B arms) come last
  case ",$slots," in *,BASE,*) ekeys=$(k16q_cbkeys | tr '\n' ' ') ;; esac
  case ",$slots," in *,REFOFF,*) dkeys=$K16Q_REFOFF ;; esac
  [ "$mode" = chk ] && dkeys=$K16Q_REFOFF
  [ -n "$Q_TAIL" ] && dfl="$dfl --kld-tail $Q_TAIL"
  [ -n "$Q_STRIDE" ] && dfl="$dfl --kld-stride $Q_STRIDE"
  [ -n "$Q_CHUNK" ] && { dfl="$dfl --kld-chunk $Q_CHUNK"; efl="--kld-chunk $Q_CHUNK"; }
  if [ "$mode" != eval ]; then
    k16q_side "$role" "$ctx" "$([ "$mode" = dump ] && echo "$words")" $dkeys; bin=$Q_BIN
    k16q_arm_verify "$lab" "$role" "${Q_EV[@]}"
    dcmd=(env "${Q_EV[@]}" "$Q_BIN" --dump-ref "$refbin" --native "$Q_PACK" --max-context "$ctx" --kv fp16 --prompt-ids "@$ids" $dfl)
  fi
  if [ "$mode" != dump ]; then
    k16q_side "$role" "$ctx" "$words" $ekeys; bin=$Q_BIN
    k16q_arm_verify "$lab" "$role" "${Q_EV[@]}"
    ecmd=(env "${Q_EV[@]}" "$Q_BIN" --kld-eval "$refbin" --native "$Q_PACK" --max-context "$ctx" $efl)
  fi
  case "$mode" in dump) cmd=("${dcmd[@]}") ;; eval) cmd=("${ecmd[@]}") ;; chk) cmd=(bash -c "$(printf '%q ' "${dcmd[@]}") && $(printf '%q ' "${ecmd[@]}")") ;; esac
  [ "${K16Q_G0ONLY:-0}" = 1 ] && return 0      # G0: the ARM check above is the whole act
  # the memory check: the scored rows of the form (the full form = n rows), 2 logit arrays in --kld-eval and the chunk check, 1 in --dump-ref
  if [ -n "$Q_TAIL$Q_STRIDE" ]; then rows=$(k16q_rows "$n" "$Q_TAIL" "${Q_STRIDE:-1}"); else rows=$n; fi
  mult=2; [ "$mode" = dump ] && mult=1
  need=$(( ((rows * V * 4 + 1073741823) / 1073741824) * mult + ${K16Q_MARGIN_GB:-8} ))
  if [ "$DRY" = 1 ]; then
    echo "DRY  k16q $lab ($mode): $(basename "$bin") ctx $ctx, $n ids from @FILE, form [dump:${dfl:- full} | eval:${efl:- full}], $rows scored rows, memory about $need GiB (logits $mult x $rows x $V x 4 B + ${K16Q_MARGIN_GB:-8} GiB), words: ${Q_EV[*]}"
    jl_leg "$lab" other "$tmo" "${cmd[@]}"; return 0
  fi
  if [ "$mode" != eval ]; then
    mkdir -p "$d"
    "$JL_PYTHON" -I -B "$HERE/k16q_ids.py" "$IN/replay/$src" "$n" "$ids" > "$d/ids.txt" 2>&1 || { jl_row "k16 $lab" nodata "NO DATA" "the id list of $src N $n could not be made ($(cat "$d/ids.txt")): no leg, no card time"; return 0; }
  fi
  avail=$(awk '/^MemAvailable:/ {printf "%d", $2/1048576}' /proc/meminfo 2> /dev/null)
  if [ "${avail:-0}" -lt "$need" ]; then jl_row "k16 $lab" nodata "NO DATA" "$mode of $n ids ($rows scored rows) needs about $need GiB of memory (logits $mult x $rows x $V x 4 B + ${K16Q_MARGIN_GB:-8} GiB); MemAvailable is ${avail:-0} GiB: no leg, no card time"; return 0; fi
  if [ "$mode" = eval ] && [ ! -s "$refbin" ]; then jl_row "k16 $lab" nodata "NO DATA" "no reference dump $refbin (the qref leg of $pt did not run): no leg, no card time"; return 0; fi
  if [ "$mode" != dump ] && ! grep -a -q -e '--kld-eval' "$bin" 2> /dev/null; then jl_row "k16 $lab" nodata "NO DATA" "the binary $bin has no word --kld-eval: no leg, no card time"; return 0; fi
  if { [ "$mode" != eval ] || [ -n "$efl" ]; } && ! grep -a -q -e '--kld-chunk' "$bin" 2> /dev/null; then jl_row "k16 $lab" nodata "NO DATA" "the binary $bin has no word --kld-chunk (no long-document mode of unit Q1: --prompt-ids @FILE, --kld-stride, --kld-chunk): no leg, no card time"; return 0; fi
  mkdir -p "$d"; k16_gate "$lab" "$d"
  jl_box_free && jl_pc_state "$PC_FILE" "$lab" || { jl_row "start $lab" fault "NO VERDICT" "the box is not free or the power state differs before the leg"; return 1; }
  echo "$(date +%T) $lab: $mode $(basename "$bin") ctx $ctx n $n rows $rows"
  jl_memguard_on; jl_leg "$lab" other "$tmo" "${cmd[@]}" > "$d/leg.log" 2>&1; sk=$?; jl_memguard_off
  [ "$mode" = chk ] && rm -f "$refbin"      # the chunk check reference is used once (6.4 GB at 8K)
  echo "$(date +%T) K16Q $lab rc $sk: $(grep -a -E '^\[(kld-eval|dump-ref)\]' "$d/leg.log" | tail -1 | cut -c1-200)"
  case "$sk" in 0|124|137) ;; *) jl_row "k16q $lab" fault "NO VERDICT" "leg $lab ended with rc $sk (see qlegs/$lab/leg.log)" ;; esac
  return 0
}
# ---- B10 bisect (unit B10-K, 5 Dec 2026; FABLE-RULING-REGR-5DEC.md section 25 item 4). ASD-STE100.
# Mode k16bis: one point = one package; N2 legs of the gate form n2-B1 (ROUTE=auto LANE=auto TRACE=1); up to B10_MAXLEG legs. After each leg the stop rule runs (b10_stop.py, one source):
#   the job STOPS at the first leg whose key differs from the key of leg 1 (MOVES); it ends after B10_MAXLEG legs with all keys equal (CLEAN); a leg with no key stops it (NO VERDICT row).
# The rows B10_MAXLEG, B10_P and B10_ALPHA are data rows of levers.ink.env; G0 checks that B10_MAXLEG = n + 1, with n = the smallest n with (1 - P)^n <= ALPHA (P = 0.25, ALPHA = 0.05: n = 11, 12 legs).
# This block is also read by the desk test test_b10.sh (it defines functions only; it needs jl_row, lev_cfg, k16_key, JL_PYTHON, HERE, MODE, OUT, DRY, jl_refuse).
B10_KEYS=()
b10_cfg() { B10_MAXLEG=$(lev_cfg B10_MAXLEG 12); B10_P=$(lev_cfg B10_P 0.25); B10_ALPHA=$(lev_cfg B10_ALPHA 0.05); }
b10_g0() {   # G0 of mode k16bis: the three data rows agree (refusal, exit 3); the plan has B10_MAXLEG legs. A dry run prints the rule.
  [ "$MODE" = k16bis ] || return 0
  local n legs; b10_cfg
  n=$("$JL_PYTHON" -I -B "$HERE/b10_stop.py" n "$B10_P" "$B10_ALPHA") || jl_refuse "b10_stop.py n $B10_P $B10_ALPHA failed: B10_P and B10_ALPHA must be numbers"
  [ "$((n + 1))" = "$B10_MAXLEG" ] || jl_refuse "B10_MAXLEG [$B10_MAXLEG] is not n + 1 = $((n + 1)) (n = $n from P $B10_P and ALPHA $B10_ALPHA): the data rows of levers.ink.env do not agree"
  legs=$(k16_plan | grep -c .); [ "$legs" = "$B10_MAXLEG" ] || jl_refuse "the plan has $legs legs, B10_MAXLEG is $B10_MAXLEG"
  [ "$DRY" = 1 ] && echo "DRY  B10 stop rule: P $B10_P ALPHA $B10_ALPHA -> n $n equal keys make the point CLEAN; cap $B10_MAXLEG legs; after each leg: key of leg i against the key of leg 1; the first difference = MOVES at leg i (the job stops); no key = NO VERDICT (the job stops); $B10_MAXLEG legs with equal keys = CLEAN"
  return 0
}
b10_after_leg() {   # b10_after_leg LAB: run after each leg of mode k16bis. Return 0 = go on, 1 = stop the loop (the caller breaks).
  local lab=$1 k r rc m; b10_cfg
  k=$(k16_key "$lab"); B10_KEYS+=("${k:-none}"); m=${#B10_KEYS[@]}
  r=$("$JL_PYTHON" -I -B "$HERE/b10_stop.py" decide --max "$B10_MAXLEG" "${B10_KEYS[@]}"); rc=$?
  echo "$(date +%T) B10 $lab: leg $m of $B10_MAXLEG, key ${k:-none}; stop rule: $r"
  case "$rc" in
    0)  return 0 ;;
    10) jl_row "b10 point" info "REPORT" "MOVES at leg $m ($lab): the key differs from the key of leg 1 ($r); the job stops here; $((B10_MAXLEG - m)) legs not run"; return 1 ;;
    11) jl_row "b10 point" info "REPORT" "CLEAN: $((m - 1)) later keys equal the key of leg 1 in $m legs ($r)"; return 1 ;;
    *)  jl_row "b10 point" fault "NO VERDICT" "leg $m ($lab) has no answers key ($r): the job stops; this is a fault, not MOVES and not CLEAN"; return 1 ;;
  esac
}
b10_trim_plan() {   # before the summary: the plan file keeps only the legs that ran (the legs after a stop are not run on purpose, not NO DATA). The full plan stays in k16-plan.full.tsv.
  [ "$MODE" = k16bis ] && [ "$DRY" != 1 ] && [ -f "$OUT/k16-plan.tsv" ] || return 0
  local l lab t; cp "$OUT/k16-plan.tsv" "$OUT/k16-plan.full.tsv"; t=$(mktemp)
  while IFS= read -r l; do lab=${l%%|*}; [ -d "$OUT/legs/$lab" ] && printf '%s\n' "$l"; done < "$OUT/k16-plan.full.tsv" > "$t"
  cat "$t" > "$OUT/k16-plan.tsv"; rm -f "$t"
}
k16_run() {
  local lab kind role pt slots grp cls words w s miss bin ex k1 k2 k3 k4 gu1 gu2 gu3 gu4 dn refk
  [ "$DRY" = 1 ] || { k16_plan > "$OUT/k16-plan.tsv"; : > "$OUT/lane.tsv"; : > "$OUT/gates.tsv"; mkdir -p "$OUT/pfxdisk"; }      # pfxdisk: the folder of the UB-T3 words (a path value must be readable at the key check)
  k16_set_check_all G0
  b10_g0
  [ "$MODE" = k16q ] && k16q_arm_g0
  if [ "$MODE" != k16q ]; then      # the 4 key checks of the step 16 text (ruling (c)), printed at the start of each job; a bad ref-keys.tsv stops the job (exit 3)
    local qpf; qpf=$(mktemp); k16_plan > "$qpf"
    "$JL_PYTHON" -I -B "$HERE/k16_summary.py" --dry "$qpf" --records "$HERE/k16-records.json" --refkeys "$REFKEYS" || { rm -f "$qpf"; jl_refuse "ref-keys.tsv ($REFKEYS) is not readable or has a bad row: the key checks cannot run"; }
    rm -f "$qpf"
  fi
  case "$MODE" in
    k16aot) [ -n "$(k16_slot AOTGRAPH)" ] || jl_row "k16 aot2" nodata "NO DATA" "slot AOTGRAPH has no value in levers.ink.env: the graph pair (AOT2) has no leg; no card time; not a loss" ;;
    k16j7) [ -n "$(k16_slot J7PLACE)" ] || jl_row "k16 j7" nodata "NO DATA" "slot J7PLACE has no value: J7 has no leg; no card time" ;;
  esac
  if [ "$MODE" = k16j7 ] && [ "$DRY" != 1 ]; then jl_rss_on "$OUT/rss-j7.txt"; fi
  while IFS="|" read -r -u 9 lab kind role pt slots grp cls; do
    [ -n "$lab" ] || continue
    words=""; miss=""
    for s in ${slots//,/ }; do
      case "$s" in -|BASE|REFOFF) ;; CPU) words="$words STRATA_ONE_LANE=1 STRATA_ONE_ROUTE=cpu" ;;
        *) w=$(k16_slot "$s"); if [ -z "$w" ]; then miss="$miss $s"; else words="$words $w"; fi ;; esac
    done
    words=${words# }
    if [ -n "$miss" ]; then jl_row "k16 $lab" nodata "NO DATA" "slot(s) with no value in levers.ink.env:$miss; no leg, no card time; not a loss"; continue; fi
    bin=$(k16_bin "$role")
    if [ "$DRY" = 1 ]; then [ -n "$words" ] && echo "DRY  key check $lab: every KEY of [$words] must be a string of $bin (else NO DATA, no card time)"
    elif [ "$role" != ref ] && [ "$role" != k16qold ] && [ "$role" != j7ref ] && [ -n "$words" ] && ! LEV_HAVE_BIN=$bin lev_have "$words"; then
      jl_row "k16 $lab" nodata "NO DATA" "the binary $bin has no key string (or no readable path) of [$words]: the lever is not in the build; no leg, no card time; not a loss"; continue
    fi
    if [ "$MODE" = k16q ]; then
      case "$lab" in qp0-*) k16q_p0 "$lab" "$kind" "$role" "$pt" ;; *) k16q_leg "$lab" "$kind" "$role" "$pt" "$slots" "$words"; case "$lab" in qchk-*) [ "$DRY" = 1 ] || k16q_chk_stop ;; esac; [ "$role" = k16one ] && [ "$DRY" != 1 ] && k16q_resolve_stop "$lab" ;; esac
      continue
    fi
    case "$role" in ref) ex="STRATA_ONE_TRACE=0" ;; j7ref) ex="" ;; j7place) ex="$words" ;; *) ex="$K16_INPL_W${K16_INPL_W:+ }$words" ;; esac
    k16_leg "$lab" "$kind" "$role" "$pt" "$ex"
    [ "$DRY" = 1 ] && continue
    case "$role" in k16one|k16aot) k16_lane "$lab" "$OUT/legs/$lab" ;; esac
    [ "$MODE" = k16bis ] && { b10_after_leg "$lab" || break; }      # B10: the stop rule
    if [ "$lab" = cpu-64k-B2 ]; then      # fail fast (19.3 row 14): the two forced-cpu keys must be equal and jobs_gu > 0; else the repeat fault is open and the gate cannot pass
      k1=$(k16_key cpu-64k-B1); k2=$(k16_key cpu-64k-B2)
      gu1=$(awk -F'\t' '$1=="cpu-64k-B1"{print $2}' "$OUT/lane.tsv" | tail -1); gu2=$(awk -F'\t' '$1=="cpu-64k-B2"{print $2}' "$OUT/lane.tsv" | tail -1)
      if [ -z "$k1" ] || [ "$k1" != "$k2" ]; then jl_row "cpu repeat" fault "NO VERDICT" "the forced-cpu keys differ or are empty (B1 ${k1:-none}, B2 ${k2:-none}): the repeat fault is open; this job gives no verdict (fail fast; a failed line does not pause the queue; go back to plan step 4)"; k16_finish; jl_finish; fi
      refk=$(awk -F'\t' '$1=="inkling2" && $2=="64K" && $6=="one" && $7=="cut8" {print $3}' "$REFKEYS" | head -1)      # step 14 text: keys that repeat but differ from the reference key go to a bisect by merge group, not to step 4
      if [ -n "$refk" ] && [ "$k1" != "$refk" ]; then jl_row "cpu reference" fault "NO VERDICT" "the forced-cpu keys repeat ($k1) but differ from the 64K reference key $refk of ref-keys.tsv: this job gives no verdict; go to a bisect by merge group (the INT bundles), not to step 4"; k16_finish; jl_finish; fi
      if ! [ "${gu1:-0}" -gt 0 ] 2> /dev/null || ! [ "${gu2:-0}" -gt 0 ] 2> /dev/null; then jl_row "cpu lane" fault "NO VERDICT" "forced-cpu leg B1 or B2 has jobs_gu 0 (B1 ${gu1:-0}, B2 ${gu2:-0}; step 14 text: jobs_gu > 0): the CPU expert path did not run; this job gives no verdict"; k16_finish; jl_finish; fi
    fi
    if [ "$lab" = cpu-64k-B4 ]; then      # step 14 text: all 4 forced-cpu keys are equal and jobs_gu > 0 (B1 and B2 were checked above)
      k1=$(k16_key cpu-64k-B1); k3=$(k16_key cpu-64k-B3); k4=$(k16_key cpu-64k-B4)
      gu3=$(awk -F'\t' '$1=="cpu-64k-B3"{print $2}' "$OUT/lane.tsv" | tail -1); gu4=$(awk -F'\t' '$1=="cpu-64k-B4"{print $2}' "$OUT/lane.tsv" | tail -1)
      if [ -z "$k3" ] || [ -z "$k4" ] || [ "$k3" != "$k1" ] || [ "$k4" != "$k1" ]; then jl_row "cpu repeat 4" fault "NO VERDICT" "the 4 forced-cpu keys are not equal (B1 ${k1:-none}, B3 ${k3:-none}, B4 ${k4:-none}): the repeat fault is open; this job gives no verdict (a failed line does not pause the queue; go back to plan step 4)"; k16_finish; jl_finish; fi
      if ! [ "${gu3:-0}" -gt 0 ] 2> /dev/null || ! [ "${gu4:-0}" -gt 0 ] 2> /dev/null; then jl_row "cpu lane 4" fault "NO VERDICT" "forced-cpu leg B3 or B4 has jobs_gu 0 (B3 ${gu3:-0}, B4 ${gu4:-0}; step 14 text: jobs_gu > 0): the CPU expert path did not run; this job gives no verdict"; k16_finish; jl_finish; fi
    fi
  done 9< <(k16_plan)
}
k16_finish() {
  [ "$K16_MODE" = 1 ] || return 0
  [ -n "${OUT:-}" ] || return 0
  [ "$MODE" = k16j7 ] && { jl_rss_off; [ -s "$OUT/rss-j7.txt" ] && jl_row "j7 rss" info "REPORT" "peak RSS of the strata process $(awk '$3>m{m=$3} END{print m+0}' "$OUT/rss-j7.txt") kB (UB-T5 page release: the RSS line of a load that runs anyway)"; }
  b10_trim_plan
  local ctl=$K16_CONTROL src sname=k16_summary.py
  [ "$MODE" = k16q ] && sname=k16q_summary.py
  [ -n "$ctl" ] || case "$MODE" in k16sba|k16sbb|k16aot) ctl=$(ls -d "$IN"/results/ink-k16-gate-1/*/ 2> /dev/null | tail -1) ;; esac
  if [ "$MODE" = k16q ]; then "$JL_PYTHON" -I -B "$HERE/k16q_summary.py" "$OUT" | tee "$OUT/k16-summary.txt"; src=${PIPESTATUS[0]}
  else "$JL_PYTHON" -I -B "$HERE/k16_summary.py" "$OUT" ${ctl:+--control "$ctl"} --records "$HERE/k16-records.json" --refkeys "$REFKEYS" | tee "$OUT/k16-summary.txt"; src=${PIPESTATUS[0]}; fi
  # review fix: the verdict of the summary goes into OUT/rows.tsv, so score.py (jl_finish) cannot give PASS on a failing or incomplete job. rc 1 = FAIL (exit 1); rc 4 = NO DATA (exit 4); other rc = fault (exit 5)
  case "$src" in
    0) jl_row "k16 summary" info "REPORT" "$sname rc 0: no FAIL row (see k16-summary.txt)" ;;
    1) jl_row "k16 summary" lever "FAIL" "$sname rc 1: at least one FAIL row; see k16-summary.txt" ;;
    4) jl_row "k16 summary" nodata "NO DATA" "$sname rc 4: NO DATA on unrun or unmeasured point(s), 0 FAIL rows (see k16-summary.txt)" ;;
    *) jl_row "k16 summary" fault "NO VERDICT" "$sname rc $src: no plan or no leg record, or the tool failed; not a lever result" ;;
  esac
  k16_set_check_all AFTER      # the files and the sides are read again: a set file or a pin that changed during the job voids the result (REFUSED, exit 3); the applied env of the Inkling2 driver is not a record (unverified), so this is a re-read, not a read of the engine env
  return 0
}

TRACE=INK_TRACE=1
CALIB_TOOL=${CALIB_TOOL:-$IN/tools/calib/calib_tool.sh}                                                                     # WP14 calib_tool.sh (desk consolidate/wp14/calib_tool.sh; the box folder is [U])
TMO_8K=$(jl_tmo 8K "$(lev_cfg LEV_TMO_8K 170)"); TMO_64K=$(jl_tmo 64K "$(lev_cfg LEV_TMO_64K 900)"); TMO_N2=$(jl_tmo N2 "$(lev_cfg LEV_TMO_N2 400)"); TMO_FAULT=$(jl_tmo FAULT 120); TMO_128K=$(jl_tmo 128K "$(lev_cfg LEV_TMO_128K 900)"); TMO_N4=$(jl_tmo N4 "$(lev_cfg LEV_TMO_N4 400)"); TMO_SSD=$(jl_tmo SSD 1800)
CALIB_SSD_FILE=${CALIB_SSD_FILE:-$PACK}      # calib-ssd (item 4): the file the SSD queue-depth probe reads (a large file of the box; the model pack by default)
JL_FAMILY=one-ink
case "$MODE" in onelane|onelane2|onelane2s|onelane2x) JL_FAMILY=one-lane ;; calib-*) JL_FAMILY=calib ;; esac
JL_KINDS="rh8k-ref rh64k-ref rhn2-ref rhfault-strict rh8k-lane rh64k-lane"
[ "$MODE" = rehearse ] && JL_REHEARSE=1

# ---- G0 (refusals, exit 3)
case "$MODE" in gate|abba|k16gate|k16sba|k16sbb|k16j7|k16aot|k16q|k16bis|j7|onelane|onelane2|onelane2s|onelane2x|rehearse|calib-pc|calib-pair-ink|calib-ssd|gate8k) ;; *) jl_refuse "MODE [$MODE]: gate, gate8k, calib-ssd, abba, j7, onelane, onelane2, onelane2s, onelane2x, rehearse, calib-pc or calib-pair-ink" ;; esac
jl_lib_pin "$LIBPIN"
[ "$DRY" = 1 ] || jl_env_clean
# SET KEY (N5c): the 5th word of the line names a B-side set of the table above; the set file, SET_SHA16 and the canonical list are then those of that set (EXP_VER and EXP_PKG are the same as v17). Calib modes: that word is the T10 job (below).
SETKEY=; case "$MODE" in calib-*) ;; *) SETKEY=${4:-} ;; esac
case "$SETKEY" in
  "") ;;
  "$LANECPU_SET") SET_FILE=$HERE/set-candidates/$LANECPU_FILE; SET_SHA16=$LANECPU_SHA16; V17CANON=$LANECPUCANON
                  [ "$DRY" = 1 ] && echo "DRY  set key $SETKEY: the set file $SET_FILE (sha16 $SET_SHA16) replaces set v17; its rows $LANE_ON and $ROUTE_CPU are the B side of the J6 lane gate" ;;
  *) jl_refuse "the set key [$SETKEY] is not a set of this job (the key is $LANECPU_SET; no word = set v17)" ;;
esac
JL_SET_RX='(INK|STRATA_ONE)'
case "$MODE" in
  calib-*) ;;
  *) jl_need_set "$REF_SET_FILE" "$REF_VER" "$REF_PKG" "$REFCANON"
     [ "${JL_SET_SHA16:-}" = "$REF_SHA16" ] || jl_refuse "the v16 reference set file sha16 ${JL_SET_SHA16:-?} is not $REF_SHA16"
     REFSW=${JL_SET_SW:-$REFCANON}
     jl_need_set "$SET_FILE" "$EXP_VER" "$EXP_PKG" "$V17CANON"
     SET2=${JL_SET_SW:-$V17CANON}
     [ "$SET_SHA16" = 0000000000000000 ] || [ "${JL_SET_SHA16:-}" = "$SET_SHA16" ] || jl_refuse "set file sha16 ${JL_SET_SHA16:-?} is not $SET_SHA16 (set v$EXP_VER of record)" ;;
esac
# THE PAIR ROW (architect section 104, 30 Nov): the set v17 has STRATA_ONE_PAIR=<pair file of the pair-ink job, installed beside the PC file>. The file does not exist before the calibration.
#   Modes before the calibration (rehearse, gate8k, onelane*, j7, calib-*): the row leaves the leg env and each leg record gets the mark "PAIR none (before the calibration)".
#   Modes gate and abba (J4+): REFUSED at G0 when the file does not exist (the product would run with no pair rates). In a dry run the file check is on with PAIR_FILE_DRY=check only.
PAIR_NONE=0; PAIR_PATH=
if [ -n "${SET2:-}" ]; then
  PAIR_ROW=$(printf '%s\n' "${SET2//,/ }" | tr ' ' '\n' | grep '^STRATA_ONE_PAIR=' | head -1)
  if [ -n "$PAIR_ROW" ]; then
    PAIR_PATH=${PAIR_ROW#STRATA_ONE_PAIR=}; PAIR_CHK=${PAIR_PATH/#\/data\/apps\/inkling2\//$IN/}      # the file is read under the job root IN (the box: /data/apps/inkling2; a desk fixture box: ONE_IN)
    [ "$DRY" = 1 ] && [ -n "${PAIR_FILE_DRY_DIR:-}" ] && PAIR_CHK=$PAIR_FILE_DRY_DIR/${PAIR_PATH##*/}      # the desk test: the same file name in another folder
    if { [ "$DRY" != 1 ] || [ "${PAIR_FILE_DRY:-}" = check ]; } && [ ! -r "$PAIR_CHK" ]; then
      case "$MODE" in
        gate|abba|k16gate|k16sba|k16sbb|k16j7|k16aot|k16q|k16bis) jl_refuse "the pair file $PAIR_PATH of the row STRATA_ONE_PAIR does not exist: the pair calibration (pair-ink and the pair-install step) has not run; the mode $MODE needs it" ;;
        *) PAIR_NONE=1; SET2=$(printf '%s\n' "${SET2//,/ }" | tr ' ' '\n' | grep -v '^STRATA_ONE_PAIR=' | paste -sd, -) ;;
      esac
    fi
  fi
fi
pair_mark() {   # pair_mark LAB DIR [CMD]: the mark in the record of a leg when the leg runs with no pair row (a dry run: prints the mark, or that the leg env has the row)
  if [ "$DRY" = 1 ]; then
    [ "$PAIR_NONE" = 1 ] && echo "DRY  mark $1: PAIR none (before the calibration)"
    case " ${3:-} " in *" STRATA_ONE_PAIR="*) echo "DRY  pair $1: STRATA_ONE_PAIR in the leg env" ;; esac
    return 0
  fi
  [ "$PAIR_NONE" = 1 ] || return 0
  echo "PAIR none (before the calibration)" > "$2/pair.txt"
  [ -n "${PAIR_ROWDONE:-}" ] || { PAIR_ROWDONE=1; jl_row "pair file" info "REPORT" "PAIR none (before the calibration): $PAIR_PATH does not exist; the row STRATA_ONE_PAIR is not in the leg env"; }
}
if [ "$DRY" != 1 ]; then
  jl_box_free || jl_refuse "the box is not free (load, engine or card): a loaded box gives wrong values"
  case "$MODE" in
    calib-ssd) [ -r "$CALIB_SSD_FILE" ] && [ -f "$HERE/ssd_probe.py" ] && [ -f "$HERE/pc_merge.py" ] || jl_refuse "calib-ssd: no CALIB_SSD_FILE $CALIB_SSD_FILE or no ssd_probe.py / pc_merge.py beside the job" ;;
    calib-*) [ -x "$CALIB_TOOL" ] || jl_refuse "no calibration tool $CALIB_TOOL (WP14): no default value is written" ;;
    *) jl_pin "$ONE" "$SHA_ONE"; jl_pin "$REF" "$SHA_REF"; jl_pin "$RPL" "$SHA_RPL"; jl_pin "$SETL/manifest.json" "$SHA_SETLM"
       [ "$SHA_RT8KM" != PINGEN ] || jl_refuse "the ink-rt8k-v1 manifest pin is not written (pingen write in the window)"; jl_pin "$SET8/manifest.json" "$SHA_RT8KM"
       if [ "$MODE" = onelane2 ] || [ "$MODE" = onelane2x ] || [ "$MODE" = abba ] || [ "${MODE#k16}" != "$MODE" ]; then [ "$SHA_SET128M" != PINGEN ] || jl_refuse "the ink-ctx128-v1 manifest pin is not written (pingen write in the window)"; jl_pin "$SET128/manifest.json" "$SHA_SET128M"; fi
       [ "$(cut -d' ' -f1 "$PACK.sha256" 2> /dev/null)" = "$PACK_SHA" ] || jl_refuse "the cached sha256 of the pack is not the pin"
       grep -q "\"binary_sha256\": \"$SHA_ONE\"" "$IN/build/$EXP_PKG/build-pass.json" 2> /dev/null || jl_refuse "$EXP_PKG build-pass does not name its binary"
       [ -x "$ONE7" ] || jl_refuse "no binary $ONE7: the package $EXP7_PKG is not installed (job one-pkg-install-ink7c-1)"; jl_pin "$ONE7" "$SHA_ONE7"
       grep -q "\"binary_sha256\": \"$SHA_ONE7\"" "$IN/build/$EXP7_PKG/build-pass.json" 2> /dev/null || jl_refuse "$EXP7_PKG build-pass does not name its binary"
       for k in STRATA_ONE_PAIR_INPL "[ink-b1] first visit with CPU tier-1 experts" "[one-lane] PIN workers" "[ink-b1] route det"; do grep -q -a -F -- "$k" "$ONE7" || jl_refuse "the binary of $EXP7_PKG has no string [$k] (it is not the INK7C1 build)"; done
       grep -q "^pair.lane.row " "${PAIR_CHK:-/nonexistent}" 2> /dev/null || jl_refuse "the pair file ${PAIR_PATH:-none} has no fact pair.lane.row: the rule has no 7 number row (STRATA_ONE_PAIR_LANE); the B legs would run the all link path and decide nothing (job ink-calib-pair-ink, step calib_pairlane)"
       [ -n "$LEV_B1_INPL" ] || jl_refuse "LEV_B1_INPL is empty: the row STRATA_ONE_PAIR_INPL (r_inpl bytes a ms, o_sync ms) has no record; the B legs would run the all link path and decide nothing (no default value in code)"
       for kv in ${SET2//,/ }; do case "$kv" in INK_*) grep -q -a -F -- "${kv%%=*}" "$ONE" || jl_refuse "the binary of $EXP_PKG has no key ${kv%%=*}" ;; esac; done
       "$JL_PYTHON" -I -B "$RPL" --selftest > /dev/null 2>&1 || jl_refuse "ink_replay.py --selftest"
       [ -f "$DRVRUN" ] || jl_refuse "no $DRVRUN beside the job (N2 fix: the driver env wrapper)"
       [ "$MODE" != j7 ] || { [ -x "$STRATA_BIN" ] || jl_refuse "no strata binary $STRATA_BIN (J7: the install of the package $J7_PKG: the folder $IN/build/$J7_PKG with the file strata and build-pass.json)"; [ -n "$SHA_J7" ] && jl_pin "$STRATA_BIN" "$SHA_J7" || jl_refuse "$J7_PKG build-pass.json has no binary_sha256 of the strata binary"; [ -r "$J7_GGUF" ] || jl_refuse "no GGUF $J7_GGUF"; }
       jl_ram_ok || jl_refuse "MemAvailable under the min_avail_kb floor of lib.conf.json ($(( $(jl_ram_floor_kb) / 1048576 )) GiB) or no floor"
       # PREREQ-P1 (30 Nov): the PC file holds the power state of the JOB (fans max, the state that one_calib.sh records after jl_fans_max and that each leg reads);
       #   G0 reads it in the same state. The box is free here (jl_box_free above), so no other job owns the fans. A refusal sets the fans back to auto.
       [ "${JL_PREFLIGHT:-0}" = 1 ] || { "$JL_HOSTPROFILE" apply > /dev/null 2>&1; "$JL_HOSTPROFILE" fans max > /dev/null 2>&1; }
       jl_pc_state "$PC_FILE" g0 || { [ "${JL_PREFLIGHT:-0}" = 1 ] || "$JL_HOSTPROFILE" fans auto > /dev/null 2>&1; jl_refuse "the box power state is not the PC file (jl_pc_state; read OUT/pc-state.tsv)"; } ;;
  esac
fi
# ---- calib-pc = J2, the MEASURING job (PREREQ-P1, 30 Nov): before, the mode called only calib_probe KEY (lane_map.py maps RECORDS; no record = rc 5) and gave 0 keys.
#   Now the mode runs the WP14 job one_calib.sh pc (beside CALIB_TOOL in the tools/calib folder): machine_probe.sh, card capability, free 2 MB blocks, the power rows;
#   one_calib.py pc writes OUT/pc-KEY.txt with the rows power.cooler_boost / power.cpu_governor / power.gpu_clock_lock. The queue line stays: ink_one_job.sh JOB calib-pc PIN.
if [ "$MODE" = calib-pc ]; then
  OC=$(dirname "$CALIB_TOOL")/one_calib.sh
  if [ "$DRY" = 1 ]; then
    echo "DRY  calib-pc: exec env JL_DIR=$JL_DIR CALIB_IN=$IN CALIB_DIR=$(dirname "$OC") bash $OC $JOB pc - $LIBPIN (one_calib.sh G0, its probes, one_calib.py pc -> OUT/pc-KEY.txt; its own score and JOB VERDICT line)"
    echo "DRY  end: one_calib.sh gives the rows and the JOB VERDICT line; nothing ran; exit 0"; exit 0
  fi
  [ -f "$OC" ] || jl_refuse "no measuring script $OC (WP14 one_calib.sh; install the tools/calib file list)"
  jl_preflight_end
  exec env JL_DIR="$JL_DIR" CALIB_IN="$IN" CALIB_DIR="$(dirname "$OC")" bash "$OC" "$JOB" pc - "$LIBPIN"
fi
# ---- K16 G0 (refusals, exit 3): the rows of the set that the gate needs; the pins of the K16 files and builds
k16_g0() {
  [ "$K16_MODE" = 1 ] || return 0
  case "$K16_ORDER" in ab|abba) ;; *) jl_refuse "K16_ORDER [$K16_ORDER]: the values are ab or abba" ;; esac
  case "$K16_AOT_HAND" in 0|1) ;; *) jl_refuse "K16_AOT_HAND [$K16_AOT_HAND]: the values are 0 or 1" ;; esac
  for w in $K16_PLAIN_PTS; do case "$w" in 8k|n2|n4|64k|128k) ;; *) jl_refuse "K16_PLAIN_PTS [$w]: the values are 8k n2 n4 64k 128k" ;; esac; done
  for w in INK_REPTRACE INK_REPDBG; do      # step 14 text (ruling (c)): the repeat probes are absent from the leg environment: not in the job environment and not in the set
    [ -z "$(printenv "$w")" ] || jl_refuse "$w is set in the job environment: the keys of the legs would be the keys of the probe (ink-cpurep-3), not of the product"
    printf '%s\n' "${SET2//,/ }" | tr ' ' '\n' | grep -q "^$w=" && jl_refuse "the set has a row $w: the repeat probe must be absent from the leg environment"
  done
  [ -r "$REFKEYS" ] || jl_refuse "no ref-keys.tsv at $REFKEYS (the reference keys of the gate, ruling (c))"
  printf '%s\n' "${SET2//,/ }" | tr ' ' '\n' | grep -q -E '^STRATA_ONE_LANE=(1|auto)$' || jl_refuse "the set has no row STRATA_ONE_LANE=1 or auto: the CPU expert path must be ON in the gate (Mo 30 Nov: required, not a question)"
  printf '%s\n' "${SET2//,/ }" | tr ' ' '\n' | grep -q '^STRATA_ONE_ROUTE=auto$' || jl_refuse "the set has no row STRATA_ONE_ROUTE=auto: the gate legs run the route rule (128K route auto two times)"
  if [ "$MODE" = k16q ]; then      # K16q2: the data rows of the long-document mode and of the chunk check (positive integers; a bad row exits 3 at G0, no card time)
    [ -n "$K16Q_OLD_PKG" ] || jl_refuse "K16Q_OLD_PKG has no value in levers.ink.env: the OLD and reference arms have no binary (the package of unit Q2)"
    for w in K16Q_STRIDE_64K K16Q_STRIDE_128K K16Q_CHUNK_64K K16Q_CHUNK_128K K16Q_CHUNK_CHK; do v=$(lev_cfg "$w"); case "$v" in ""|*[!0-9]*|0*) jl_refuse "$w [$v]: a positive integer is needed (data row of levers.ink.env)" ;; esac; done
    for w in K16Q_TAIL_8K K16Q_STRIDE_8K K16Q_CHUNK_8K K16Q_TAIL_64K K16Q_TAIL_128K; do v=$(lev_cfg "$w"); case "$v" in "") ;; *[!0-9]*|0*) jl_refuse "$w [$v]: empty (off) or a positive integer is needed (data row of levers.ink.env)" ;; esac; done
    v=$(lev_cfg K16Q_CHK_TOL); case "$v" in ""|*[!0-9.]*) jl_refuse "K16Q_CHK_TOL [$v]: a number is needed (data row of levers.ink.env)" ;; esac
    [ "$K16Q_CHUNK_CHK" -lt "$(lev_cfg K16Q_N_8K 8000)" ] || jl_refuse "K16Q_CHUNK_CHK $K16Q_CHUNK_CHK is not smaller than the 8K id count $(lev_cfg K16Q_N_8K 8000): the chunk check would be one chunk (ruling section 3)"
    [ -z "$(lev_cfg K16Q_STRIDE_8K)$(lev_cfg K16Q_TAIL_8K)$(lev_cfg K16Q_CHUNK_8K)" ] || jl_refuse "a K16Q_*_8K row has a value: 8K stays the full form (no flag; ruling section 2)"
    if [ "$DRY" = 1 ]; then echo "DRY  K16Q G0: OLD and reference arms on package $K16Q_OLD_PKG (pin: binary_sha256 of its build-pass.json; the string --kld-chunk must be in the binary); rows: 64K stride $(lev_cfg K16Q_STRIDE_64K) chunk $(lev_cfg K16Q_CHUNK_64K), 128K stride $(lev_cfg K16Q_STRIDE_128K) chunk $(lev_cfg K16Q_CHUNK_128K), 8K full form; chunk check chunk $K16Q_CHUNK_CHK tolerance $(lev_cfg K16Q_CHK_TOL)"; fi
  fi
  if [ "$DRY" = 1 ]; then echo "DRY  K16 G0: order $K16_ORDER; the set has the lane and route rows; pins of ink-long-v1-cut8 ($SHA_CUT8M), the builds ($EXP_PKG$([ "$MODE" = k16aot ] && echo ", $K16_AOT_PKG: same commit, BUILD-INPUTS.sha256")$([ "$MODE" = k16j7 ] && echo ", $J7_PKG, the GGUF $J7_GGUF"))"; return 0; fi
  jl_pin "$SETL_CUT8/manifest.json" "$SHA_CUT8M"
  [ -n "${SHA_REFKEYS:-}" ] && jl_pin "$REFKEYS" "$SHA_REFKEYS" || jl_refuse "SHA_REFKEYS is empty in pins.env: ref-keys.tsv has no pin"
  case "$MODE" in
    k16aot) [ -x "$ONEAOT" ] || jl_refuse "no binary $ONEAOT: the generated build $K16_AOT_PKG is not installed"; jl_pin "$ONEAOT" "$SHA_AOT"
            grep -q "\"binary_sha256\": \"$SHA_AOT\"" "$IN/build/$K16_AOT_PKG/build-pass.json" 2> /dev/null || jl_refuse "$K16_AOT_PKG build-pass does not name its binary"
            [ -r "$IN/build/$K16_AOT_PKG/BUILD-INPUTS.sha256" ] || jl_refuse "no BUILD-INPUTS.sha256 in $K16_AOT_PKG: a build with no generator inputs is a hand edit (19.12.10 risk 7)"
            c1=$(sed -n 's/.*"commit": *"\([0-9a-f]*\)".*/\1/p' "$IN/build/$EXP_PKG/build-pass.json" | head -1); c2=$(sed -n 's/.*"commit": *"\([0-9a-f]*\)".*/\1/p' "$IN/build/$K16_AOT_PKG/build-pass.json" | head -1)
            [ -n "$c1" ] && [ "$c1" = "$c2" ] || jl_refuse "the commit of $EXP_PKG ($c1) is not the commit of $K16_AOT_PKG ($c2): the compare is generated against hand build of ONE commit" ;;
    k16q)   [ -x "$QOLD" ] || jl_refuse "no binary $QOLD: the harness package $K16Q_OLD_PKG of unit Q2 is not installed (x5/Q2/REPORT.md, install step)"; jl_pin "$QOLD" "$SHA_QOLD"
            grep -q "\"binary_sha256\": \"$SHA_QOLD\"" "$IN/build/$K16Q_OLD_PKG/build-pass.json" 2> /dev/null || jl_refuse "$K16Q_OLD_PKG build-pass does not name its binary"
            grep -a -q -e '--kld-chunk' "$QOLD" || jl_refuse "the binary $QOLD has no word --kld-chunk: it is not the harness build of unit Q2 (Q2 fails: do not run 64K and 128K, go back to the architect)" ;;
    k16j7)  [ -x "$STRATA_BIN" ] || jl_refuse "no strata binary $STRATA_BIN (J7: package $J7_PKG)"; if [ -n "$SHA_J7" ]; then jl_pin "$STRATA_BIN" "$SHA_J7"; else jl_refuse "$J7_PKG build-pass.json has no binary_sha256 of the strata binary"; fi; [ -r "$J7_GGUF" ] || jl_refuse "no GGUF file $J7_GGUF" ;;
  esac
}
k16_g0
jl_preflight_end      # JL_PREFLIGHT=1 (qadd.py G11 step 4): the refusals above ran for real; nothing else runs
echo "$(date +%T) $JOB: mode $MODE; set v$EXP_VER on $EXP_PKG against v$REF_VER on $REF_PKG"
if [ "$DRY" = 1 ]; then
  echo "DRY  G0: the library pin; no INK_*; v16 reference set sha16 $REF_SHA16; set v$EXP_VER; pins (both binaries from build-pass, ink_replay.py, ink-long-v1, ink-rt8k-v1, pack); each INK key in the product binary; MemAvailable >= 24 GiB; jl_box_free (the band of calib_probes.json: load, MemAvailable fraction, no engine, card free); jl_pc_state of $PC_FILE"
  echo "DRY  timeouts: 8K $TMO_8K s, 64K $TMO_64K s, 128K $TMO_128K s, N2 $TMO_N2 s, N4 $TMO_N4 s, fault $TMO_FAULT s"
  OUT=OUT
fi

# ---- legs (data: label, kind, role, set, split, ctx) -> ink_replay.py or ink_ms.py; the SR 19 count of the lever legs
trace_word() {   # trace_word ROLE: the trace switch of a leg (architect section 118, N6): a one-product leg with the set rows (v17, v18) uses STRATA_ONE_TRACE=1, which REPLACES the set row STRATA_ONE_TRACE=0 of that name;
  #   the old-binary legs (ref, j7ref) and the legs with no new row (unset, j7) keep INK_TRACE=1 (the old name; a leg never holds both names: the product refuses STRATA_ONE_TRACE=0 with INK_TRACE=1)
  case "$1" in v17|v18|v7|k16one|k16aot|k16plain) echo "STRATA_ONE_TRACE=1" ;; *) echo "$TRACE" ;; esac
}
trace_mark() {   # trace_mark LAB DIR ROLE CMD: the leg record names the instrument switch and the set value it replaces
  local tw sv; tw=$(trace_word "$3"); sv=$(printf '%s\n' "${SET2//,/ }" | tr ' ' '\n' | sed -n 's/^STRATA_ONE_TRACE=//p' | head -1)
  if [ "$DRY" = 1 ]; then echo "DRY  trace $1: $(printf '%s\n' $4 | grep -E '^(INK|STRATA_ONE)_TRACE=' | paste -sd' ' -)"; return 0; fi
  [ "$tw" = "STRATA_ONE_TRACE=1" ] && echo "instrument: STRATA_ONE_TRACE=1 (set value ${sv:-none})" > "$2/instrument.txt"
  return 0
}
side_of() {   # side_of ROLE CTX [EXTRA...]
  local role=$1 ctx=$2 s kv; shift 2
  case "$role" in
    ref) s="BIN=$REF PACK=$PACK"; for kv in ${REFSW//,/ }; do s="$s $kv"; done ;;
    unset) s="BIN=$ONE PACK=$PACK"; for kv in ${REFSW//,/ }; do s="$s $kv"; done ;;
    v17) s="BIN=$ONE PACK=$PACK"; for kv in ${SET2//,/ }; do s="$s $kv"; done ;;
    j7ref) s="BIN=$REF PACK=$J7_GGUF"; for kv in ${REFSW//,/ } $GGUF_SW; do s="$s $kv"; done ;;
    j7) s="BIN=$STRATA_BIN PACK=$J7_GGUF"; for kv in $(printf '%s\n' ${SET2//,/ } | grep '^INK_') $GGUF_SW; do s="$s $kv"; done ;;      # every ONE (STRATA_ONE_*) row unset: the INK_ rows of the set + the GGUF switches (N5b3: one word a line; the quoted form gave ONE line that grep took whole: every ONE row of the set was in the j7 legs)
    v18) s="BIN=$ONE PACK=$PACK"; for kv in ${SET2//,/ } ${V18ROWS//,/ }; do s="$s $kv"; done ;;
    v7) s="BIN=$ONE7 PACK=$PACK"; for kv in ${SET2//,/ }; do s="$s $kv"; done ;;
    k16one) s="BIN=$ONE PACK=$PACK"; for kv in ${SET2//,/ }; do s="$s $kv"; done ;;      # K16: the one build with the set of the gate
    k16qold) s="BIN=$QOLD PACK=$PACK"; for kv in ${REFSW//,/ }; do s="$s $kv"; done ;;      # K16q2: the harness build of the old tree (package K16Q_OLD_PKG), the v16 words (the words of the role ref)
    k16aot) s="BIN=$ONEAOT PACK=$PACK"; for kv in ${SET2//,/ }; do s="$s $kv"; done ;;      # K16: the generated build (AOT), the same set
    k16plain) s="BIN=$ONE PACK=$PACK"; for kv in ${SET2//,/ }; do s="$s $kv"; done ;;      # K16 plain (the L0 form, REGR ruling section 3): the WHOLE set; the slot L0 adds STRATA_ONE_LANE=0 STRATA_ONE_ROUTE=off (the profile, PC and pair rows stay)
    j7place) s="BIN=$STRATA_BIN PACK=$J7_GGUF"; for kv in $(printf '%s\n' ${SET2//,/ } | grep '^INK_') $GGUF_PLACE_SW; do s="$s $kv"; done ;;      # K16 J7: the INK_ rows + the GGUF words without the alias INK_E2_GGUF; the words of the slot J7PLACE come as extra
      # ink-lane-b1-1: the same set as v17, the binary of ink-one-v7
    *) jl_refuse "role [$role]" ;;
  esac
  local tw; tw=$(trace_word "$role")
  case " $* " in *" STRATA_ONE_TRACE="*) tw="" ;; esac      # a leg that sets STRATA_ONE_TRACE itself (the j7 T1c legs: the trace file path): its value replaces the set row and no INK_TRACE=1 is added
  local x=" $* $tw " w out=""      # one key, one value: a word of the side with the key of an extra word is dropped (JLN2; the [U] "later word wins" note of README section 12 no longer matters)
  for w in $s; do case "$w" in *=*) case "$x" in *" ${w%%=*}="*) continue ;; esac ;; esac; out="$out $w"; done
  echo "${out# } $* $tw --max-context $ctx"
}
leg_say() {   # leg_say LAB DIR RC KIND (D6, 30 Nov): at once after a leg: the result line of the driver (read tok/s, write ms a token, task time, answers key).
  #   The result line is the last line "NAME: PASS | ..." (or FAIL) of DIR/leg.log; NAME is the label of the driver, not LAB (the form that score.py reads: one_text(leg.log), ": PASS |", "| answers KEY").
  #   The key of each base leg (KIND anchor) of a point is compared with the first base leg of the point; a base leg with another key, or above its limit (rc 124 or 137), stops the job (FABLE-PLAN-1850 section E 1).
  #   A lever leg (KIND lever) with another key than the base legs is printed (LEV KEY DIFFERS): the scorer gives the row (class A = FAIL, report = answers row). The job goes on, so one lever does not stop 49 rows.
  #   LEV_STOP_ON=all: the same stop for every leg.
  local lab=$1 d=$2 rc=$3 kind=${4:-lever} ln key pt kf base stop=0
  ln=$(grep -aE '^[^ ]+: (PASS|FAIL) \|' "$d/leg.log" 2> /dev/null | tail -1 | cut -c1-700)
  key=$(printf '%s' "$ln" | sed -n 's/.*| answers \([0-9a-f]\{16\}\).*/\1/p')
  pt=${LEG_PT:-x}; kf=$OUT/keys.$pt; base=""; [ -s "$kf" ] && base=$(cat "$kf")
  echo "$(date +%T) LEG $lab $kind rc $rc: ${ln:-no result line}"
  if [ -z "$key" ]; then echo "$(date +%T) LEG $lab: NO KEY in the result line"
  elif [ "$kind" = anchor ] && [ -z "$base" ]; then printf '%s\n' "$key" > "$kf"; echo "$(date +%T) LEG $lab: base key of $pt = $key"
  elif [ -n "$base" ] && [ "$base" != "$key" ]; then
    if [ "$kind" = anchor ] || [ "${LEV_STOP_ON:-base}" = all ]; then stop=1; echo "KEY DIFFERS at $pt: $lab key $key, first base leg $base"
    else echo "LEV KEY DIFFERS at $pt: $lab key $key, base key $base (lever answer row; the job goes on)"; fi
  fi
  case "$rc" in 124|137) if [ "$kind" = anchor ] || [ "${LEV_STOP_ON:-base}" = all ]; then stop=1; echo "LIMIT: $lab ran above its limit (rc $rc)"; else echo "LIMIT: lever leg $lab ran above its limit (rc $rc); the job goes on"; fi ;; esac
  [ "$stop" = 1 ] && { jl_row "stop $lab" fault "NO VERDICT" "leg $lab: a base leg with another answers key or above its limit (rc $rc); the job stops (FABLE-PLAN-1850 section E 1)"; jl_finish; }
  return 0
}
lane_say() {   # lane_say LAB DIR RC (ink-lane-abc-1, 30 Nov; ink-lane-b1c-1: the B legs need the line [ink-b1] route det and a key; ink-lane-b1-1: the stop rule is jobs = 0 where the rule chose cpu): after a B leg (AB1: lane on, route cpu) and a C leg (AB2: route link): the PRECOND line, the route tally and the key repeat (B1 B2, C1 C2).
  #   B precond: experts on host > 0 (the "[InkCUDA] Loaded ... / N host" line), jobs_gu + jobs_dn > 0 (the exit "[one-lane] STATE" line, core/one_lane.hpp:420-432) and route n_cpu > 0 (one_route_note, ink_e2.h:266-270).
  #   The FIRST B leg with a false precond stops the job at once (NO DATA: the lane does not run, the rest decides nothing). A later B leg with a false precond is a NO DATA row.
  #   A key that differs between B1 and B2 (or C1 and C2) stops the job at once (Fable: the key must repeat).
  local lab=$1 d=$2 rc=$3 grp pt tx host dem st gu dn rt cpu ln key kf ok=1 why=""
  case "$lab" in lv-ab1-*-B[12]) grp=B ;; lv-cpu-*-B[12]) grp=F ;; lv-ab2-*-B[12]) grp=C ;; *) return 0 ;; esac
  pt=$(printf '%s' "$lab" | cut -d- -f3)
  tx=$(grep -rahE '\[ink-e2\] demote|\[InkCUDA\] Loaded|\[one-lane\] STATE|\[one-core\] STATE' "$d" 2> /dev/null)
  host=$(printf '%s\n' "$tx" | grep -a '\[InkCUDA\] Loaded' | tail -1 | sed -n 's#.*/ \([0-9][0-9]*\) host.*#\1#p')
  dem=$(printf '%s\n' "$tx" | grep -ac '\[ink-e2\] demote')
  st=$(printf '%s\n' "$tx" | grep -a '\[one-lane\] STATE' | grep -a '"why":"exit"' | tail -1)
  gu=$(printf '%s' "$st" | sed -n 's/.*"jobs_gu":\([0-9]*\).*/\1/p'); dn=$(printf '%s' "$st" | sed -n 's/.*"jobs_dn":\([0-9]*\).*/\1/p')
  rt=$(printf '%s\n' "$tx" | grep -a '\[one-core\] STATE' | tail -1 | sed -n 's/.*"route": *\({[^}]*}\).*/\1/p')
  cpu=$(printf '%s' "$rt" | sed -n 's/.*"cpu": *\([0-9]*\).*/\1/p')
  echo "$(date +%T) PRECOND $lab ($grp, $pt, sessions ${MSN:-1} by --n): experts on host ${host:-none}, demote lines $dem, jobs_gu ${gu:-none}, jobs_dn ${dn:-none}, route tally ${rt:-none} (n_cpu ${cpu:-none})"
  if [ "$grp" = B ] && ! grep -rqa -F "[ink-b1] route det" "$d" 2> /dev/null; then   # ink-lane-b1c-1: the B legs run the deterministic route (INK7C1); no line = the old route ran = the answers do not repeat
    jl_row "precond $lab" fault "NO VERDICT" "the B leg $lab has no line [ink-b1] route det: the deterministic route did not run (the route must be auto with the row STRATA_ONE_PAIR_LANE, and the binary must be ink-one-v7c): the job stops"; true
  fi
  if [ "$grp" = B ]; then
    : # 21:3x fix: the load line prints 0 host experts (demotes come after the load) and the engine prints no route tally; the proof of CPU work is jobs > 0 only (host and n_cpu are printed, not checked)
    if [ "${cpu:-0}" -gt 0 ] 2> /dev/null; then   # ink-lane-b1-1: the rule chose the CPU for n_cpu experts: the lane must have run jobs
      [ $(( ${gu:-0} + ${dn:-0} )) -gt 0 ] 2> /dev/null || { ok=0; why="$why route n_cpu $cpu and jobs_gu + jobs_dn = 0;"; }
    else jl_row "precond $lab" info "REPORT" "the rule chose no CPU expert (route n_cpu ${cpu:-none}, tally ${rt:-none}): the all link path; jobs_gu ${gu:-none} jobs_dn ${dn:-none}; no stop"
    fi
    :
    if [ "$ok" = 0 ]; then
      jl_row "precond $lab" nodata "NO DATA" "the CPU expert path did not run in the B leg:$why the leg decides nothing (not a loss)"
      if [ ! -e "$OUT/precond.first" ]; then echo "$lab" > "$OUT/precond.first"; echo "STOP: the first B leg has a false precond: the job stops"; true; fi
    fi
    [ -e "$OUT/precond.first" ] || echo "$lab" > "$OUT/precond.first"
  elif [ "$grp" = F ]; then jl_row "precond $lab" info "REPORT" "forced cpu leg: route tally ${rt:-none} (n_cpu ${cpu:-none}), jobs_gu ${gu:-none}, jobs_dn ${dn:-none}"
  elif [ "$grp" = C ] && [ "${cpu:-0}" -gt 0 ] 2> /dev/null; then jl_row "precond $lab" info "REPORT" "C leg (route link) has route n_cpu $cpu: the route did not act as asked"
  fi
  ln=$(grep -aE '^[^ ]+: (PASS|FAIL) \|' "$d/leg.log" 2> /dev/null | tail -1); [ -z "$ln" ] && ln=$(grep -aE '^[^ ]+: (PASS|FAIL) \|' "$d/$lab.log" 2> /dev/null | tail -1)
  key=$(printf '%s' "$ln" | sed -n 's/.*| answers \([0-9a-f]\{16\}\).*/\1/p'); kf=$OUT/lk.${lab%[12]}
  if [ -n "$key" ]; then
    if [ "${lab: -1}" = 1 ]; then printf '%s\n' "$key" > "$kf.1"
    elif [ -s "$kf.1" ] && [ "$(cat "$kf.1")" != "$key" ]; then
      echo "KEY DOES NOT REPEAT at $pt: $lab key $key, first leg $(cat "$kf.1")"
      jl_row "repeat $lab" fault "NO VERDICT" "the answers key $key of $lab differs from $(cat "$kf.1") of the first leg of the same side: the job stops (Fable: the key must repeat)"; true
    fi
  fi
  if [ "$grp" = B ] && [ -z "$key" ]; then   # ink-lane-b1c-1: a B leg has a key, and B1 and B2 of one point have the same key (the check above stops at a differing key)
    jl_row "repeat $lab" fault "NO VERDICT" "the B leg $lab has no answers key: B1 and B2 must both have a key and the keys must be equal: the job stops"; true
  fi
  echo "$(date +%T) B1LEG $lab: jobs_gu ${gu:-none} jobs_dn ${dn:-none} route ${rt:-none} (n_cpu ${cpu:-none}) key ${key:-none}"
  return 0
}
rp_leg() {   # rp_leg LABEL KIND ROLE SETDIR SPLIT CTX TMO [EXTRA words of the side]
  local lab=$1 kind=$2 role=$3 set=$4 split=$5 ctx=$6 tmo=$7 d=$OUT/legs/$1 rc; shift 7
  local cmd=("$JL_PYTHON" -I -B "$RPL" "$set" "$split" --side "$(side_of "$role" "$ctx" "$@")" --round 1 --job "$JOB" --out "$d")
  # ink-final-dim-1: ink-ctx128-v1 has no learn split (manifest + measure/ctx128-01.json only): ink_replay.py skips the warm-up with LEARN=off (the form of ink-dim128-1, script 0c791181).
  [ "$(basename "$set")" = ink-ctx128-v1 ] && cmd=(env LEARN=off "${cmd[@]}")
  if [ "$DRY" = 1 ]; then pair_mark "$lab" "$d" "${cmd[*]}"; trace_mark "$lab" "$d" "$role" "${cmd[*]}"; k16_gate "$lab" "$d"; jl_leg "$lab" "$kind" "$tmo" "${cmd[@]}"; return 0; fi
  mkdir -p "$d"; pair_mark "$lab" "$d"; trace_mark "$lab" "$d" "$role" "${cmd[*]}"
  k16_gate "$lab" "$d"
  jl_box_free && jl_pc_state "$PC_FILE" "$lab" || { jl_row "start $lab" fault "NO VERDICT" "the box is not free or the power state differs before the leg"; return 1; }
  echo "$(date +%T) $lab: $(printf '%q ' "${cmd[@]}" | cut -c1-240)"
  jl_memguard_on
  jl_leg "$lab" "$kind" "$tmo" "${cmd[@]}" > "$d/leg.log" 2>&1; rc=$?
  jl_memguard_off; leg_say "$lab" "$d" "$rc" "$kind"; lane_say "$lab" "$d" "$rc"
  [ "$kind" = lever ] && jl_lever_result "$lab" "$([ "$rc" = 0 ] && echo 0 || echo 1)"
  return 0
}
ms_leg() {   # ms_leg LABEL KIND ROLE TMO [EXTRA...]: N2 legs, the form of ink_b139_oc3.sh leg2 (ink_ms.py leg, --n 2 --convs 4)
  local lab=$1 kind=$2 role=$3 tmo=$4 d=$OUT/legs/$1 rc=0; shift 4
  local cmd=(env INK_REPLAY_DIR=$IN/stage2 INK_ENVLOG_SECS=$((tmo + 30)) INK_READS=$IN/results/replay-reads.jsonl "$JL_PYTHON" -I -B "$DRVRUN" "$DRV" leg "$SETN2" --n "${MSN:-2}" --side "$(side_of "$role" 32768 "$@")" --label "$lab" --out "$d")
  if [ "$DRY" = 1 ]; then pair_mark "$lab" "$d" "${cmd[*]}"; trace_mark "$lab" "$d" "$role" "${cmd[*]}"; k16_gate "$lab" "$d"; jl_leg "$lab" "$kind" "$tmo" "${cmd[@]}"; return 0; fi
  mkdir -p "$d"; pair_mark "$lab" "$d"; trace_mark "$lab" "$d" "$role" "${cmd[*]}"
  k16_gate "$lab" "$d"
  jl_box_free && jl_pc_state "$PC_FILE" "$lab" || { jl_row "start $lab" fault "NO VERDICT" "the box is not free or the power state differs before the leg"; return 1; }
  jl_leg "$lab" "$kind" "$tmo" "${cmd[@]}" > "$d/leg.log" 2>&1; rc=$?
  echo "$rc" > "$d/$lab.rc"; leg_say "$lab" "$d" "$rc" "$kind"; lane_say "$lab" "$d" "$rc"
  [ "$kind" = lever ] && jl_lever_result "$lab" "$([ "$rc" = 0 ] && echo 0 || echo 1)"
  return 0
}
calib_probe() {   # calib_probe KEY: one number from the WP14 tool; a missing number leaves the key out (the scorer: NO VERDICT, no default value)
  local k=$1 v
  if [ "$DRY" = 1 ]; then echo "DRY  probe $k: $CALIB_TOOL probe $k"; return 0; fi
  v=$("$CALIB_TOOL" probe "$k" 2> "$OUT/probe-$k.err" | tail -1)
  case "$v" in ''|*[!0-9.eE+-]*) echo "probe $k: no number ($v)"; return 0 ;; esac
  printf '%s\t%s\t%s\n' "$k" "$v" "$JOB/probe-$k" >> "$OUT/probes.tsv"
}
# ---- the lever legs (JLN2): one table, read by the legs and by mode.json (no second list). A = v17, B = A + the lever switch. Prices in card seconds: 8K leg 50, 64K 140, N2 52, N4 63.
lev_table() {   # NAME|POINT|METRIC|ABBA|IDENT|CHK|SWITCH|TIER (|BATCH|POS for ABBA 2). POINT 8k | 64k | n2 | n4. ABBA 1 = 4 legs A1 B1 B2 A2, 0 = a pair A B, 2 = the tier-2 form: ONE B leg between the shared A legs of its batch (1 A for each 6 B; POS F = first of the batch, L = last). TIER 1 = gap, fold, UQK and adapter levers; 2 = the off switches. IDENT equal = class A gate; report = answers may differ (answer rows). CHK 1 = the key must be in the binary.
  local tca=0; [ "${LEV_TREECOST_ABBA:-0}" = 1 ] && tca=1
  echo "SWAP|n4|task|0|equal|0|$LEV_SWAP|1"                                       # 126 s
  echo "LKT|8k|write|1|equal|0|$LEV_LKT|1"                                        # 200 s
  echo "LKT|64k|write|0|equal|0|$LEV_LKT|1"                                      # 280 s
  echo "OVL|64k|write|0|equal|0|$LEV_OVL|1"                                      # 280 s
  local n v sw; [ "$MODE" = abba ] && [ -n "$LEV_FIN" ] && for ABP in 8k n2 n4 64k 128k; do [ "$ABP" = 128k ] && echo "REF|$ABP|task|5|report|0|-|1"; echo "AB1|$ABP|task|8|report|1|$LEV_AB1_SW|1"; case "$ABP" in n2|64k) echo "CPU|$ABP|task|7|equal|1|$LEV_CPU_SW|1" ;; esac; done   # ink-final-dim-1
  [ "$MODE" = abba ] && [ -z "$LEV_FIN" ] && for ABP in n2 n4 64k 128k; do echo "REF|$ABP|task|5|report|0|-|1"; for n in 1 2 3; do v=LEV_AB${n}_SW; sw=${!v}; [ -n "$sw" ] && echo "AB$n|$ABP|task|1|equal|1|$sw|1"; done; done   # ink-lane-abc-1: points in the order N2 N4 64K 128K (fast first); REF = the old binary leg of the point
  [ -n "$LEV_TCMS" ] && { echo "TCMS|n2|task|0|report|1|$LEV_TCMS|1"; echo "TCMS|n4|task|0|report|1|$LEV_TCMS|1"; }                     # 104 + 126 s (class B bar: IDENT is a report)
  [ -n "$LEV_SCHED" ] && { echo "SCHED|n2|task|0|equal|0|$LEV_SCHED|1"; echo "SCHED|n4|task|0|equal|0|$LEV_SCHED|1"; }                  # 104 + 126 s
  [ -n "$LEV_TREECOST" ] && { echo "TREECOST|64k|write|$tca|equal|1|$LEV_TREECOST|1"; echo "TREECOST|8k|write|0|equal|1|$LEV_TREECOST|1"; }   # 280 s (ABBA 560) + the 8K control pair 100 s
  [ -n "$LEV_PXCW" ] && echo "PXCW|64k|write|0|equal|1|$LEV_PXCW|1"              # 280 s
  [ -n "$LEV_ASYNC" ] && { echo "ASYNC|8k|write|0|equal|1|$LEV_ASYNC|1"; echo "ASYNC|64k|write|0|equal|1|$LEV_ASYNC|1"; }                 # 100 + 280 s
  [ -n "$LEV_LOWBIT" ] && { echo "LOWBIT|8k|write|0|report|1|$LEV_LOWBIT|1"; echo "LOWBIT|64k|write|0|report|1|$LEV_LOWBIT|1"; }         # 100 + 280 s
  [ -n "$LEV_DOMAIN" ] && { echo "DOMAIN|64k|write|0|equal|1|$LEV_DOMAIN|1"; echo "DOMAIN|8k|write|0|equal|1|$LEV_DOMAIN|1"; }            # 280 + 100 s
  return 0
}
offsw_table() {   # the groups of offsw.ink.tbl as tier-2 rows: NAME|POINT|METRIC|2|IDENT|CHK|SWITCHES|2|BATCH|POS. One B leg a group between the shared A legs of its batch: 1 A for each 6 B (A B B B B B B A). CHK 2 = a word whose key is not in the binary is left out of the group
  local g pt sw note n i b pos met P x
  local -a G=() PT=() S=()
  [ -n "$LEV_OFFSW" ] && [ -r "$HERE/offsw.ink.tbl" ] || return 0
  while IFS='|' read -r g pt sw note; do
    case "$g" in ''|\#*) continue ;; esac
    case "$pt" in 8k|n2) G+=("$g"); PT+=("$pt"); S+=("$sw") ;; esac
  done < "$HERE/offsw.ink.tbl"
  for P in 8k n2; do
    n=0; for x in "${PT[@]}"; do [ "$x" = "$P" ] && n=$((n + 1)); done
    i=0; met=write; [ "$P" = n2 ] && met=task
    for x in "${!G[@]}"; do
      [ "${PT[$x]}" = "$P" ] || continue
      b=$((i / 6 + 1)); pos=""; [ $((i % 6)) = 0 ] && pos=F; { [ $((i % 6)) = 5 ] || [ $((i + 1)) = "$n" ]; } && pos=${pos}L
      echo "${G[$x]}|$P|$met|2|report|2|${S[$x]}|2|b$b|$pos"
      i=$((i + 1))
    done
  done
  return 0
}
lev_filter() {   # lev_filter: drops the rows that the ruling of the architect removes (LEV_DROP_SW: names or switch keys, a list with commas or spaces; the table is keyed by switch, a ruling only removes rows)
  local l nm d hit
  while IFS= read -r l; do
    nm=${l%%|*}; hit=0
    for d in ${LEV_DROP//,/ }; do
      [ "$nm" = "$d" ] && hit=1
      case "|$l" in *" $d="*|*"|$d="*) hit=1 ;; esac
    done
    [ "$hit" = 1 ] || echo "$l"
  done
}
lev_have() {   # lev_have SWITCHES: 0 when every KEY of KEY=VALUE is a string of the product binary (a path value must be readable); LEV_NOCHECK=1 skips the check
  local w k v
  [ "${LEV_NOCHECK:-0}" = 1 ] && return 0
  for w in $1; do
    case "$w" in *=*) k=${w%%=*}; v=${w#*=} ;; *) continue ;; esac
    grep -q -a -F -- "$k" "${LEV_HAVE_BIN:-$ONE}" 2> /dev/null || return 1
    case "$v" in /*) [ -r "$v" ] || return 1 ;; esac
  done
  return 0
}
lev_leg() {   # lev_leg LABEL KIND POINT [SWITCHES]. N5e: an anchor leg takes the role LEV_ANCHOR_ROLE (v17 or ref) and, when the role is not v17, the words LEV_ANCHOR_SW
  local lab=$1 kind=$2 pt=$3 role=v17; shift 3
  [ -n "${LEG_ROLE:-}" ] && { role=$LEG_ROLE; set -- "$LEV_ANCHOR_SW"; }      # ink-lane-abc-1: the old binary leg (role ref) with the words of LEV_ANCHOR_SW
  [ "$MODE" = abba ] && [ "$kind" = anchor ] && [ "$LEV_ANCHOR_ROLE" != v17 ] && { role=$LEV_ANCHOR_ROLE; set -- "$LEV_ANCHOR_SW"; }
  [ "$kind" = lever ] && [ -n "${LEV_LEVER_ROLE:-}" ] && role=$LEV_LEVER_ROLE      # ink-lane-b1-1: a lever (B) leg runs the binary of its role (v7); an anchor (A) leg keeps v17 (ink-one-v6)
  LEG_PT=$pt
  case "$pt" in
    8k) rp_leg "$lab" "$kind" "$role" "$SET8" measure 32768 "$TMO_8K" ${1:+"$1"} ;;
    64k) rp_leg "$lab" "$kind" "$role" "$SETL" measure 65536 "$TMO_64K" ${1:+"$1"} ;;
    128k) rp_leg "$lab" "$kind" "$role" "$SET128" measure 131072 "$TMO_128K" ${1:+"$1"} ;;
    n2|n4) MSN=${pt#n} ms_leg "$lab" "$kind" "$role" "$([ "$pt" = n4 ] && echo "$TMO_N4" || echo "$TMO_N2")" ${1:+"$1"} ;;
    *) jl_refuse "lever point [$pt]" ;;
  esac
}
w2_state() {   # w2_state SWITCHES: 0 when a switch key is a form that leaves state on the card or in a file (job rule 5)
  local w f
  for w in $1; do for f in $LEV_STATE_FORMS; do [ "${w%%=*}" = "$f" ] && return 0; done; done
  return 1
}
w2_overlap() {   # w2_overlap SW1 SW2: 0 when the two switch lists have a key in common (one key one value: X and Y would change the same row; job rule 1, the same base)
  local a b
  for a in $1; do for b in $2; do [ "${a%%=*}" = "${b%%=*}" ] && return 0; done; done
  return 1
}
w2_plan() {   # w2_plan: rows in, rows out. The pairs (ab 0) of tier-1 levers of ONE point become shared blocks A X Y Y X A: two rows with ab 3, BATCH w2N, POS X then Y. A row that cannot share (a state form, a key in common,
  # no partner) stays a pair; BATCH w2-refused:REASON tells lev_run to write an info row. LEV_WAY2=0 = no block.
  local -a R=(); local l i j n=0 nm pt met ab idt chk sw tier b p nm2 pt2 met2 ab2 idt2 chk2 sw2 t2 b2 p2 found
  local used=" "
  while IFS= read -r l; do [ -n "$l" ] && R+=("$l"); done
  for i in "${!R[@]}"; do
    [[ "$used" == *" $i "* ]] && continue
    IFS='|' read -r nm pt met ab idt chk sw tier b p <<< "${R[$i]}"
    if [ "${LEV_WAY2:-1}" != 1 ] || [ "$ab" != 0 ]; then echo "${R[$i]}"; continue; fi
    if w2_state "$sw"; then echo "$nm|$pt|$met|$ab|$idt|$chk|$sw|$tier|w2-refused:the form leaves state on the card or in a file (rule 5)|"; continue; fi
    found=""
    for ((j = i + 1; j < ${#R[@]}; j++)); do
      [[ "$used" == *" $j "* ]] && continue
      IFS='|' read -r nm2 pt2 met2 ab2 idt2 chk2 sw2 t2 b2 p2 <<< "${R[$j]}"
      [ "$pt2" = "$pt" ] && [ "$ab2" = 0 ] && [ "$t2" = "$tier" ] && ! w2_state "$sw2" && ! w2_overlap "$sw" "$sw2" && { found=$j; break; }
    done
    if [ -z "$found" ]; then echo "${R[$i]}"; continue; fi
    n=$((n + 1)); used="$used$found "
    echo "$nm|$pt|$met|3|$idt|$chk|$sw|$tier|w2$n|X"
    echo "$nm2|$pt2|$met2|3|$idt2|$chk2|$sw2|$t2|w2$n|Y"
  done
  return 0
}
lev_pick() {   # lev_pick: mode abba: the rows of the levers in LEV_ABBA_LIST, each as one full ABBA block (ab 1); a name is NAME or NAME:POINT
  local l nm pt met ab idt chk sw tier b p e hit abo bt ps
  while IFS= read -r l; do
    IFS='|' read -r nm pt met ab idt chk sw tier b p <<< "$l"; hit=0; abo=1; bt=""; ps=""
    for e in ${LEV_ABBA_LIST//,/ }; do [ "$e" = "$nm" ] || [ "$e" = "$nm:$pt" ] && hit=1; [ "$e" = "$nm:$pt:pair" ] && { hit=1; abo=0; }; [ "$e" = "$nm:$pt:chainF" ] && { hit=1; abo=4; bt=abc; ps=F; }; [ "$e" = "$nm:$pt:chainL" ] && { hit=1; abo=4; bt=abc; ps=L; }; [ "$e" = "$nm:$pt:ref" ] && { hit=1; abo=5; }; [ "$e" = "$nm:fin" ] && { hit=1; abo=$ab; }; done   # D4: NAME:POINT:pair = one pair A B; abc: chainF = A1 B1 B2, chainL = C1 C2 A2 (A legs shared), ref = the old binary leg
    [ "$hit" = 1 ] && echo "$nm|$pt|$met|$abo|$idt|$chk|$sw|$tier|$bt|$ps"
  done
  return 0
}
lev_w2_row() {   # one row of a shared block (ab 3): X: A1 X1 | Y: Y1 Y2 then X2 A2. The legs of a lever that is not in the binary do not run (NO DATA); the other lever of the block still has its view (A X X A or A Y Y A).
  local w=lv-w2-$batch-$pt- ok=1
  if [ "$pos" = X ]; then W2_XOK=0; W2_A1=0; W2_XSW=$sw; fi
  if [ "$DRY" != 1 ] && [ "$chk" = 1 ] && ! lev_have "$sw"; then
    jl_row "lever $nm $pt" nodata "NO DATA" "the product binary has no key or no file of [$sw] (the lever is not stacked yet): the legs did not run; not a loss"; ok=0
  fi
  if [ "$pos" = X ]; then
    if [ "$ok" = 1 ]; then lev_leg "${w}A1" anchor "$pt"; W2_A1=1; lev_leg "${w}X1" lever "$pt" "$sw"; W2_XOK=1; fi
  else
    if [ "$ok" = 1 ]; then [ "$W2_A1" = 1 ] || { lev_leg "${w}A1" anchor "$pt"; W2_A1=1; }; lev_leg "${w}Y1" lever "$pt" "$sw"; lev_leg "${w}Y2" lever "$pt" "$sw"; fi
    [ "$W2_XOK" = 1 ] && lev_leg "${w}X2" lever "$pt" "$W2_XSW"
    [ "$W2_A1" = 1 ] && lev_leg "${w}A2" anchor "$pt"
  fi
  return 0
}
lev_run() {
  local nm pt met ab idt chk sw tier batch pos s lc px
  W2_XOK=0; W2_A1=0; W2_XSW=''
  # the row of the plan: A1 X1 Y1 Y2 X2 A2 = the two views (A1 X1 X2 A2) and (A1 Y1 Y2 A2) (job rules: 1 one base v17 and no common key; 2 each leg is its own process with its own engine load and warm-up (rp_leg);
  #   3 the clock of the two A legs: the scorer gate; 4 the old result: the group of the answers of the reference leg and the two A legs; 5 no form that leaves state)
  while IFS='|' read -r nm pt met ab idt chk sw tier batch pos; do
    [ -n "$nm" ] || continue
    [ "${tier:-1}" -le "${LEV_TIER_MAX:-2}" ] || continue
    jl_pairlane_env_refuse "$sw"
    case "$batch" in w2-refused:*) [ "$DRY" = 1 ] || jl_row "w2 $nm $pt" info "REPORT" "not in a shared block: ${batch#w2-refused:}; it runs as a pair" ;; esac
    if [ "$ab" = 3 ]; then lev_w2_row; continue; fi
    lc=$(printf '%s' "$nm" | tr 'A-Z' 'a-z'); px=${lc%%-*}; s=lv-$lc-$pt-
    if [ "$chk" = 2 ] && [ "$DRY" != 1 ]; then      # an off-switch group: the words whose key is in the binary stay
      local keep="" drop="" w
      for w in $sw; do if lev_have "$w"; then keep="$keep $w"; else drop="$drop $w"; fi; done
      sw=${keep# }
      [ -z "$drop" ] || jl_row "offsw $nm" info "REPORT" "keys not in the product binary, left out of the group:$drop"
      [ -n "$sw" ] || { jl_row "lever $nm $pt" nodata "NO DATA" "no key of the group is in the product binary: the legs did not run; not a loss"; continue; }
      jl_row "offsw $nm members" info "REPORT" "the group runs with: $sw (a FAIL, LOSS or crash of the group: run the members one by one, rule R5)"
    fi
    if [ "$DRY" != 1 ] && [ "$chk" = 1 ] && ! lev_have "$sw"; then
      jl_row "lever $nm $pt" nodata "NO DATA" "the product binary has no key or no file of [$sw] (the lever is not stacked yet): the legs did not run; not a loss"; continue
    fi
    if [ "$ab" = 8 ]; then lev_leg "${s}B1" lever "$pt" "$sw"; continue; fi      # ink-final-dim-1: ONE v7c leg (route auto) a point
    if [ "$ab" = 7 ]; then lev_leg "${s}B1" lever "$pt" "$sw"; lev_leg "${s}B2" lever "$pt" "$sw"; continue; fi      # ink-final-dim-1: 2 forced-cpu legs (key and repeat)
    if [ "$ab" = 5 ]; then LEG_ROLE=ref lev_leg "lv-ref-$pt-A" anchor "$pt"; continue; fi      # ink-lane-abc-1: the old binary leg of the point
    if [ "$ab" = 4 ]; then      # ink-lane-abc-1: A1 B1 B2 (pos F) then C1 C2 A2 (pos L); the A legs are shared by the two views
      case "$pos" in F) lev_leg "lv-$batch-$pt-A1" anchor "$pt" ;; esac
      lev_leg "${s}B1" lever "$pt" "$sw"; lev_leg "${s}B2" lever "$pt" "$sw"
      case "$pos" in L) lev_leg "lv-$batch-$pt-A2" anchor "$pt" ;; esac
      continue
    fi
    if [ "$ab" = 2 ]; then      # tier 2: one B leg between the shared A legs of the batch
      case "$pos" in *F*) lev_leg "lv-$px-$batch-$pt-A1" anchor "$pt" ;; esac
      lev_leg "${s}B" lever "$pt" "$sw"
      case "$pos" in *L*) lev_leg "lv-$px-$batch-$pt-A2" anchor "$pt" ;; esac
    elif [ "$ab" = 1 ]; then lev_leg "${s}A1" anchor "$pt"; lev_leg "${s}B1" lever "$pt" "$sw"; lev_leg "${s}B2" lever "$pt" "$sw"; lev_leg "${s}A2" anchor "$pt"
    else lev_leg "${s}A" anchor "$pt"; lev_leg "${s}B" lever "$pt" "$sw"; fi
  done
}
t14_run() {   # the T-14 trace leg (J6-LEG.PXCW.txt): one 64K leg with the trace on and STRATA_ONE_T14=1; no pair, no timed verdict
  [ -n "$LEV_T14" ] || return 0
  if [ "$DRY" != 1 ] && ! lev_have "$LEV_T14"; then jl_row "lever PXCWT 64k" nodata "NO DATA" "the product binary has no key of [$LEV_T14] (PXCWT is not stacked yet): the trace leg did not run; not a loss"; return 0; fi
  lev_leg lv-pxcwt-64k-T lever 64k "$LEV_T14"
}
# CLKOFF (L5): ABBA at 8K and 64K, A = offset 0 / 0, B = the chosen offsets. A set needs root, so the job never sets: it checks the state before each phase (jl_clkoff_state; a state that
#   differs = NO DATA for the legs of the phase, the one sudo command for Mo in the row). Order: A1 of both points, B1 B2 of both, A2 of both (2 switches: Mo, or CLKOFF_WAIT_S). Price 4 x 50 + 4 x 140 = 760 s.
#   The clock offset is hardware state: A and B legs run the same switches (v17). The busy clocks and the temperature of each leg are read from its env.gpu record by the scorer (row CLKOFF).
clkoff_phase() {   # clkoff_phase SM MEM KIND LABEL...: wait CLKOFF_WAIT_S for the state, then run the legs, or give NO DATA rows
  local sm=$1 mem=$2 kind=$3 lab w=0 rc x; shift 3
  if [ "$DRY" = 1 ]; then echo "DRY  clkoff phase: offset $sm / $mem (jl_clkoff_state), legs $*"
  else
    while :; do jl_clkoff_state "$sm" "$mem" "phase-$1"; rc=$?; { [ "$rc" = 0 ] || [ "$rc" = 2 ] || [ "$w" -ge "${CLKOFF_WAIT_S:-0}" ]; } && break; sleep 10; w=$((w + 10)); done
    [ "$rc" = 0 ] || { for lab in "$@"; do jl_row "clkoff $lab" nodata "NO DATA" "the card clock offset is not $sm / $mem: the leg did not run; not a loss"; done; return 0; }
  fi
  for lab in "$@"; do x=${lab#lv-clkoff-}; lev_leg "$lab" "$kind" "${x%%-*}"; done
}
clkoff_run() {
  [ -n "$LEV_CLKOFF_SM$LEV_CLKOFF_MEM" ] || return 0
  local sm=${LEV_CLKOFF_SM:-0} mem=${LEV_CLKOFF_MEM:-0}
  if [ "$DRY" != 1 ]; then      # the range check never sets (one_clkoff.sh check): a value outside the measured range or the cap of Mo's hardware rule = no leg
    bash "$JL_CLKOFF_TOOL" check "$sm" "$mem" > "$OUT/clkoff-range.txt" 2>&1 || { jl_row "clkoff range" nodata "NO DATA" "$(head -1 "$OUT/clkoff-range.txt"): the CLKOFF legs did not run; not a loss"; return 0; }
  fi
  clkoff_phase 0 0 anchor lv-clkoff-8k-A1 lv-clkoff-64k-A1
  clkoff_phase "$sm" "$mem" lever lv-clkoff-8k-B1 lv-clkoff-8k-B2 lv-clkoff-64k-B1 lv-clkoff-64k-B2
  clkoff_phase 0 0 anchor lv-clkoff-8k-A2 lv-clkoff-64k-A2
  [ "$DRY" = 1 ] || { jl_clkoff_state 0 0 "end" > /dev/null || jl_row "clkoff end" info "REPORT" "the card clock offset is not 0 / 0 at the end of the job: Mo restores it: sudo bash $JL_CLKOFF_TOOL restore"; }
}

# ---- calib-pair-ink: the records of the route values (WP11c, 29 Nov). The job only measures: it writes RECORDS; the writer one_calib.py (WP14) makes the pair file; the mapper
#   lane_map.py (WP14, data lane_map.json) gives each number through CALIB_TOOL probe KEY. No number is made here (rule 20). The key names are the pair_key names of lane_map.json.
#   t_link, t_card, o_cpu, stage copy rate: the route probe, form of job b129 (FAEP 4 step N5: fixed demote:K legs at 8K, K = 1, 5, 10). ROUTE_KS is the b129 K list [E].
#   The command is box input (CALIB_ROUTE_CMD, [U]: not on the desk). It gets CALIB_ROUTE_K and CALIB_REC_DIR in its environment and appends calib_value rows to
#   $CALIB_REC_DIR/calib-route-1.jsonl: keys pair.route.t_link_ms, pair.route.t_card_ms, pair.route.stage_copy_gbps, pair.route.cpu_open_ms (the cost of one empty doorbell ring).
#   r_cpu and t_row: no new leg. lane_map.py t10 reads the T10 records of the lane-ON CPU legs of the job ink-gate-onelane-1 (the newest result folder; CALIB_T10_FILES overrides)
#   and adds pair.route.cpu_gbps and pair.route.cpu_row_ms rows to the same route file (the writer reads ONE route file).
ROUTE_KS="1 5 10"
CALIB_DIR=${CALIB_DIR:-$(dirname "$CALIB_TOOL")}
[ -z "${CALIB_ROUTE_CMD:-}" ] && [ -f "$HERE/route_cal.sh" ] && CALIB_ROUTE_CMD="bash $HERE/route_cal.sh"   # ROUTECAL (29 Nov): the route probe command of the job library form (route_cal.sh + route_probe.py + route_probe.json in this folder)
calib_route() {
  local k rec=$OUT/records
  if [ "$DRY" = 1 ]; then for k in $ROUTE_KS; do jl_leg "8k-route-$k" other "$TMO_8K" env CALIB_JOB=$JOB CALIB_T10_JOB=$T10_JOB CALIB_ROUTE_K=$k bash -c '$CALIB_ROUTE_CMD'; done; return 0; fi
  mkdir -p "$rec"; export CALIB_REC_DIR=$rec
  if [ -z "${CALIB_ROUTE_CMD:-}" ]; then
    jl_row "route probe" fault "NO VERDICT" "no CALIB_ROUTE_CMD: t_link, t_card, o_cpu and the stage copy rate have no record (E8, E10 d)"; return 0
  fi
  for k in $ROUTE_KS; do
    jl_box_free || { jl_row "route probe K=$k" fault "NO VERDICT" "the box is not free"; continue; }
    jl_leg "8k-route-$k" other "$TMO_8K" env CALIB_JOB=$JOB CALIB_T10_JOB=$T10_JOB CALIB_ROUTE_K=$k bash -c "$CALIB_ROUTE_CMD" > "$OUT/route-$k.log" 2>&1 || jl_row "route probe K=$k" fault "NO VERDICT" "the route leg gave rc $? (see route-$k.log)"
  done
}
# the J6 result whose T10 records the pair job reads (final window, 30 Nov 03:0x): the exact job name given by the window as the 5th word of the line (the key "t10_job" of the fields file: args[4]) or CALIB_T10_JOB;
#   else the newest result folder of ink-gate-onelane-* (J6 and its tail jobs). The name ink-gate-onelane-1 is no longer fixed.
T10_JOB=${CALIB_T10_JOB:-}; case "$MODE" in calib-*) T10_JOB=${4:-$T10_JOB} ;; esac; export CALIB_T10_JOB=$T10_JOB      # N5c: the 5th word is the T10 job in the calib modes only (in the other modes it is the set key)
t10_dir() {   # t10_dir RESULTS_DIR [JOB [MAXMIN]]: prints the newest result folder of the J6 line (JOB: exactly that job), empty if none; MAXMIN: a folder older than that many minutes does not count
  local base=$1 j=${2:-} mm=${3:-} d
  if [ -n "$j" ]; then d=$(ls -dt "$base/$j/"*/ 2> /dev/null | head -1); else d=$(ls -dt "$base"/ink-gate-onelane-*/*/ 2> /dev/null | head -1); fi
  [ -n "$d" ] || return 0
  if [ -n "$mm" ] && [ -z "$(find "$d" -maxdepth 0 -mmin "-$mm" 2> /dev/null)" ]; then return 0; fi
  printf '%s\n' "$d"
}
t10_why() {   # t10_why RESULTS_DIR JOB MAXMIN: the reason that a named J6 result is not usable (empty = usable): missing, or older than MAXMIN minutes
  [ -n "${2:-}" ] || return 0
  [ -n "$(t10_dir "$1" "$2")" ] || { echo "the J6 result of the job $2 is missing (no folder in $1/$2/)"; return 0; }
  [ -n "$(t10_dir "$1" "$2" "$3")" ] || echo "the J6 result of the job $2 is older than $3 minutes (the line of this window names a result of an earlier run)"
}
calib_t10() {
  local rec=$OUT/records files d why
  if [ "$DRY" = 1 ]; then echo "DRY  t10: $CALIB_DIR/lane_map.py t10 FILES (the T10 records of the lane-ON legs of the J6 line ${T10_JOB:-newest ink-gate-onelane-*}) -> the route file"; return 0; fi
  mkdir -p "$rec"; files=${CALIB_T10_FILES:-}
  if [ -z "$files" ]; then   # [U] the file name form of a leg folder is not read on the box: any *.err of a *-cpu-* leg folder; the parser skips every line that is not a T10 record
    why=$(t10_why "$IN/results" "$T10_JOB" "${CALIB_T10_MAX_MIN:-1440}")
    if [ -n "$why" ]; then jl_row "t10 rows" fault "NO VERDICT" "REFUSED: $why; r_cpu and t_row have no record (E8)"; return 0; fi
    d=$(t10_dir "$IN/results" "$T10_JOB")
    [ -n "$d" ] && files=$(find "$d" -path '*-cpu-*' -name '*.err' 2> /dev/null | sort | tr '\n' ' ')
  fi
  if [ -z "$files" ]; then jl_row "t10 rows" fault "NO VERDICT" "no T10 record of a lane-ON leg: r_cpu and t_row have no record (E8)"; return 0; fi
  # shellcheck disable=SC2086
  if "$JL_PYTHON" -I -B "$CALIB_DIR/lane_map.py" t10 $files > "$OUT/t10.out" 2> "$OUT/t10.err"; then cat "$OUT/t10.out" >> "$rec/calib-route-1.jsonl"
  else jl_row "t10 rows" fault "NO VERDICT" "lane_map.py t10 gave rc $?: $(head -c 160 "$OUT/t10.out")"; fi
}
calib_pair() {   # the pair file from the records (the WP14 writer). CALIB_PAIR and CALIB_PC then feed CALIB_TOOL probe.
  local rec=$OUT/records last
  if [ "$DRY" = 1 ]; then echo "DRY  pair: $CALIB_DIR/one_calib.py pair ink RECORDS OUT; CALIB_PAIR = the pair file; CALIB_PC = $PC_FILE"; return 0; fi
  mkdir -p "$rec"
  last=$(ls -d "$IN/results/"*calib-pc*/*/records 2> /dev/null | tail -1)   # the machine records of the newest PC calibration (the pair file name needs the PC key)
  [ -n "$last" ] && cp "$last"/machine-*.jsonl "$rec"/ 2> /dev/null
  "$JL_PYTHON" -I -B "$CALIB_DIR/one_calib.py" pair ink "$rec" "$OUT" > "$OUT/writer.log" 2>&1 || { jl_row "pair file" fault "NO VERDICT" "one_calib.py gave rc $?: $(tail -1 "$OUT/writer.log" | cut -c1-200)"; return 0; }
  CALIB_PAIR=$(ls "$OUT"/pair-*-ink.txt 2> /dev/null | tail -1); export CALIB_PAIR; export CALIB_PC=$PC_FILE
}

# ---- calib-ssd (items 4 and 5, GAP-LEGS): the SSD queue-depth calibration (own key list one/ssd_qd.json: pc.ssd.mbps.qd<N>) and the write-back into the PC file. The job only measures: ssd_probe.py writes the calib_value rows;
#   pc_merge.py makes a NEW PC file ($OUT/pc-<key>.txt, the file for pc-install) from the newest PC file ($IN/pc, or CALIB_PC_BASE) with: the qd rows (2 values or more), and the I1 / I2 A/B verdicts pc.verdict.direct_dma /
#   pc.verdict.io_pcores when the records calib-ab-*.jsonl of the A/B legs exist (newest result folders, or CALIB_AB_FILES). A key with no record keeps its NOVERDICT row: no default value.
ssd_run() {
  local rec=$OUT/records base abf="" f a=()
  if [ "$DRY" = 1 ]; then
    jl_leg ssd-probe other "$TMO_SSD" "$JL_PYTHON" -I -B "$HERE/ssd_probe.py" "$CALIB_SSD_FILE" --cfg "$HERE/ssd_qd.json" --out "OUT/records/calib-ssd-1.jsonl"
    echo "DRY  merge: $HERE/pc_merge.py BASE_PC OUT/pc-KEY.txt --ssd OUT/records/calib-ssd-1.jsonl --ab <calib-ab-*.jsonl of the A/B legs>"; return 0
  fi
  mkdir -p "$rec"
  jl_box_free || { jl_row "ssd probe" fault "NO VERDICT" "the box is not free"; return 0; }
  jl_leg ssd-probe other "$TMO_SSD" "$JL_PYTHON" -I -B "$HERE/ssd_probe.py" "$CALIB_SSD_FILE" --cfg "$HERE/ssd_qd.json" --out "$rec/calib-ssd-1.jsonl" > "$OUT/ssd.log" 2>&1 || jl_row "ssd probe" fault "NO VERDICT" "ssd_probe.py gave rc $? (see ssd.log): a depth with no value stays NOVERDICT"
  base=${CALIB_PC_BASE:-$(ls -t "$IN"/pc/pc-*.txt 2> /dev/null | head -1)}
  [ -n "$base" ] && [ -f "$base" ] || { jl_row "pc merge" nodata "NO DATA" "no base PC file (CALIB_PC_BASE or $IN/pc/pc-*.txt): nothing to write back"; return 0; }
  abf=${CALIB_AB_FILES:-$(ls -t "$IN"/results/*/*/records/calib-ab-*.jsonl 2> /dev/null | tr '\n' ' ')}
  for f in $abf; do a+=(--ab "$f"); done
  "$JL_PYTHON" -I -B "$HERE/pc_merge.py" "$base" "$OUT/$(basename "$base")" ${a[@]+"${a[@]}"} --probes "$JL_DIR/calib_probes.json" --ssd "$rec/calib-ssd-1.jsonl" > "$OUT/pc-merge.log" 2>&1 \
    && jl_row "pc merge" info "REPORT" "$(tail -1 "$OUT/pc-merge.log" | cut -c1-200); the new PC file $OUT/$(basename "$base") is the file for pc-install" || jl_row "pc merge" fault "NO VERDICT" "pc_merge.py gave rc $? (see pc-merge.log)"
}

# ---- pairlane (port of ds_one_job.sh calib_pairlane, joblib-p14/one/ds_one_job.sh:264-272; lever block, lane mapper, 30 Nov 2026)
# The STRATA_ONE_PAIR_LANE row (architect ruling 30 Nov 00:00; consolidate/gap/readsplit/PAIRLANE-KEYMAP.txt): the SAME profile row as the lane and the route, made by wp14 lane_map.py from the pair file.
#   The facts file has the fact pair.lane.row (7 fields) only when all 7 fields have a record; else no fact, no row (NO DATA, not a default).
#   The body bytes (LANE_BYTES) come from the fact pair.lane.ref_bytes of the pair file: route_probe.py writes it from the engine log lines "[ink-e2] demote slab" (the MiB the engine freed / its experts).
#   No --bytes option and no typed number (the DeepSeek form has an env PAIRLANE_BYTES; it is not ported). The job appends the fact to the pair profile (jl_pair_profile_add); no leg switch, no Adopter.
calib_pairlane() {
  local lm=$CALIB_DIR/lane_map.py rc
  if [ "$DRY" = 1 ]; then echo "DRY  pairlane: $lm row --pair CALIB_PAIR --pc $PC_FILE --engine ink --out OUT/pair-lane.facts; jl_pair_profile_add CALIB_PAIR OUT/pair-lane.facts (the facts pair.lane.row and pair.lane.ref_bytes go INTO the pair profile)"; return 0; fi
  [ -n "${CALIB_PAIR:-}" ] && [ -f "$lm" ] || { jl_row "pair lane row" nodata "NO DATA" "no pair file or no lane_map.py: STRATA_ONE_PAIR_LANE has no record (the cost rule auto has NO VERDICT)"; return 0; }
  "$JL_PYTHON" -I -B "$lm" row --pair "$CALIB_PAIR" --pc "$PC_FILE" --engine ink --out "$OUT/pair-lane.facts" > "$OUT/pair-lane.out" 2>&1; rc=$?
  if [ "$rc" = 0 ] && grep -q '^pair.lane.row ' "$OUT/pair-lane.facts" 2> /dev/null; then
    jl_pair_profile_add "$CALIB_PAIR" "$OUT/pair-lane.facts" && jl_row "pair lane row" info "REPORT" "in the pair profile $(basename "$CALIB_PAIR"): $(grep '^STRATA_ONE_PAIR_LANE=' "$OUT/pair-lane.out" | head -1)" || jl_row "pair lane row" fault "NO VERDICT" "the row could not be added to the pair profile $CALIB_PAIR"
  else jl_row "pair lane row" nodata "NO DATA" "lane_map.py rc $rc: $(grep '^NO VERDICT' "$OUT/pair-lane.out" | head -2 | tr '\n' ' ' | cut -c1-240); the cost rule auto has NO VERDICT"; fi
}
# ---- end pairlane

# ---- start
if [ "$DRY" != 1 ]; then
  jl_out "$IN/results" "$JOB"; jl_trap
  jl_fans_max
  JL_BIN_SHA=$SHA_ONE
fi
# the data of the scorer (mode.json): the groups of the identity rows and the lists of the legs
G8="ref-8k"; GN2="ref-n2"
mode_json() {   # mode_json (a one-line JSON, written by python from the arguments: no hand-made quotes)
  [ "$DRY" = 1 ] && [ -z "${INK_DRY_MODEJSON:-}" ] && return 0
  local OUT=${OUT:-}; [ "$DRY" = 1 ] && { OUT=$INK_DRY_MODEJSON; mkdir -p "$OUT"; }     # the desk test of mode.json (test_wp11.sh): the dry plan writes mode.json there
  "$JL_PYTHON" -I -B - "$OUT/mode.json" "$JOB" "$MODE" "$LIBPIN" "${JL_REHEARSE:-0}" "$HERE/ONE-PREDICTION.jsonl" "$( if [ "$MODE" = abba ]; then { lev_table | lev_filter | lev_pick; offsw_table | lev_filter | lev_pick; }; else { lev_table | lev_filter | w2_plan; offsw_table | lev_filter; }; fi)" "$([ -n "$LEV_T14" ] && echo 1)" "$([ -n "$LEV_CLKOFF_SM$LEV_CLKOFF_MEM" ] && echo 1)" "$J7_LANE" "$J7_LOWBIT" "$(k16_plan)" << 'PY'
import json, sys
o, job, mode, pin, reh, pred = sys.argv[1:7]
M = {"job": job, "mode": {"gate": "one-ink", "onelane": "one-lane", "onelane2": "one-lane", "onelane2s": "one-lane", "onelane2x": "one-lane", "rehearse": "one-ink-rehearse", "j7": "one-ink", "abba": "one-ink", "gate8k": "one-ink", "k16gate": "one-ink", "k16sba": "one-ink", "k16sbb": "one-ink", "k16j7": "one-ink", "k16aot": "one-ink", "k16q": "one-ink", "k16bis": "one-ink"}.get(mode, mode), "lib_pin": pin, "rehearse": reh == "1", "e2": True, "run_tags": "", "e2_tags": "e2"}
REFLEG = {"8k": "8k-v17-1", "64k": "of64b1-B1", "n2": "ofn2b1-B1", "n4": "ofn4b1-B1"}      # the leg of the gate with the v17 answers at the point (job rule 4: the old result the A legs must equal)


def lever_entries(M, text):
    """the lever rows of the table (lev_table | lev_filter | w2_plan; offsw_table): one entry and one identity group a lever view. ab 0 pair, 1 ABBA, 2 tier-2 batch (one B between shared A legs),
    3 the shared block A X Y Y X A (way 2: the view of X is A1 X1 X2 A2, the view of Y is A1 Y1 Y2 A2; a SCREEN row, the exit gates stay full ABBA)."""
    M["lever"] = []
    seen = set()
    for ln in [x for x in text.splitlines() if x.strip()]:
        nm, pt, met, ab, idt, chk, sw, tier, batch, pos = (ln.split("|") + [""] * 10)[:10]
        t2, t3 = ab == "2", ab == "3"
        if ab == "5":      # ink-lane-abc-1: the old binary leg: a kind only, no lever row
            M["kinds"]["lv-ref-%s-A" % pt] = "anchor"
            continue
        s = "lv-%s-%s-" % (nm.lower(), pt)
        if ab == "8":      # ink-final-dim-1: one v7c leg a point; at 128K the key group old against v7c
            M["kinds"][s + "B1"] = "lever"
            if pt == "128k": M["groups"].append({"name": "DIM 128K old against v7c (key)", "labels": ["lv-ref-128k-A", s + "B1"], "expect": "report"})
            continue
        if ab == "7":      # the forced-cpu pair: key repeat is the group
            labs = [s + "B1", s + "B2"]
            for x in labs: M["kinds"][x] = "lever"
            M["lever"].append({"name": "%s %s" % (nm, pt), "key": "%s_%s" % (nm, pt), "labs": labs, "abba": False, "metric": met, "tier": 1})
            M["groups"].append({"name": "lever %s %s (repeat)" % (nm, pt), "labels": labs, "expect": "equal"})
            continue
        t4 = ab == "4"
        ab = ab in ("1", "3", "4")
        s = "lv-%s-%s-" % (nm.lower(), pt)
        if t3:
            w = "lv-w2-%s-%s-" % (batch, pos == "X" and "x" or "y") if False else "lv-w2-%s-%s-" % (batch, pt)
            labs = [w + "A1", w + pos + "1", w + pos + "2", w + "A2"]
        elif t2:      # tier 2: A1 and A2 are the shared legs of the batch; the group has the one B leg
            px = nm.lower().split("-")[0]
            labs = ["lv-%s-%s-%s-A1" % (px, batch, pt), s + "B", "lv-%s-%s-%s-A2" % (px, batch, pt)]
        elif t4:
            labs = ["lv-%s-%s-A1" % (batch, pt), s + "B1", s + "B2", "lv-%s-%s-A2" % (batch, pt)]
        else:
            labs = [s + x for x in (("A1", "B1", "B2", "A2") if ab else ("A", "B"))]
        for x in labs:
            M["kinds"][x] = "anchor" if "A" in x.rsplit("-", 1)[1] else "lever"
        M["lever"].append({"name": "%s %s" % (nm, pt), "key": "%s_%s" % (nm, pt), "labs": labs, "abba": ab, "metric": met, "tier": int(tier or 1),
                           **({"tier2": True} if t2 else {}), **({"screen": True, "nodata_if_missing": True} if t3 else {})})
        M["groups"].append({"name": "lever %s %s" % (nm, pt), "labels": labs, "expect": idt})
        if t3 and labs[0] not in seen:      # job rule 4: the old result from the A legs: the two A legs equal the v17 answers of the gate at the same point
            seen.add(labs[0])
            M["groups"].append({"name": "w2 %s %s A legs (old result)" % (batch, pt), "labels": [REFLEG.get(pt, "8k-v17-1"), labs[0], labs[3]], "expect": "equal"})


if mode == "abba":      # the follow-up job: only the lever blocks
    M["kinds"], M["groups"], M["speed"] = {}, [], []
    lever_entries(M, sys.argv[7])
if mode == "rehearse":      # N5b3: the rehearsal leg of the seeded fault passes only on the strict-rule line of the seed name (rc 2)
    M["kinds"] = {"rhfault-strict": "fault"}
    M["expect_fault"] = {"rhfault-strict": "STRATA_ONE_STRICT=1 with the set row STRATA_ONE_SEED_NO_READER that has no reader"}
    M["fault_rule"] = {"rhfault-strict": "STRATA_ONE_SEED_NO_READER"}
if mode in ("gate", "gate8k"):
    M["kinds"] = {"8k-ref-1": "anchor", "8k-unset-1": "lever", "8k-v17-1": "lever", "8k-alias-1": "lever", "8k-dead-1": "lever", "fault-strict-1": "fault"}
    M["expect_fault"] = {"fault-strict-1": "STRATA_ONE_STRICT=1 with the set row STRATA_ONE_SEED_NO_READER that has no reader"}
    M["fault_rule"] = {"fault-strict-1": "STRATA_ONE_SEED_NO_READER"}      # the strict-rule line of this name must be the ONLY [one-fault] line of the leg
    M["groups"] = [{"name": "8k", "labels": ["8k-ref-1", "8k-unset-1", "8k-v17-1", "8k-alias-1", "8k-dead-1"], "expect": "equal", "tps": True},
                   {"name": "n2", "labels": ["n2-ref-1", "n2-v17-1"], "expect": "equal"}]
    M["speed"] = [{"name": "S8", "labs": [["s8b%d-%s" % (k, x) for x in ("A1", "B1", "B2", "A2")] for k in (1, 2, 3, 4)], "kind": "write8"}]
    # E7 widened (BASELINE-OLD-FORK.md, Mo 29 Nov 20:0x): every row of the baseline table is a NOLOSS row of score.py against the old fork (A = ref = ink-b121stk-v1 with set v16) of THIS job;
    # B = v17 (the one engine with the new levers). expect_gain rows: a row that is only equal is reported as "no gain from the new lever".
    import os
    abba = lambda pre, n: [["%s%d-%s" % (pre, k, x) for x in ("A1", "B1", "B2", "A2")] for k in range(1, n + 1)]
    k64, kn = int(os.environ.get("OLD_K64", "2")), int(os.environ.get("OLD_KN", "2"))
    s8, b64, n1, n2, n4 = abba("s8b", 4), abba("of64b", k64), abba("ofn1b", kn), abba("ofn2b", kn), abba("ofn4b", kn)
    M["oldfork"] = [{"name": "8K write ms/token", "kind": "write8", "labs": s8, "expect_gain": False},
                    {"name": "8K read", "kind": "read8", "labs": s8, "expect_gain": False},
                    {"name": "64K write ms/token", "kind": "write64", "labs": b64, "expect_gain": True},
                    {"name": "64K read", "kind": "read64", "labs": b64, "expect_gain": True},
                    {"name": "32K N1 task", "kind": "taskn", "labs": n1, "expect_gain": False},
                    {"name": "32K N2 task", "kind": "taskn", "labs": n2, "expect_gain": True},
                    {"name": "32K N4 task", "kind": "taskn", "labs": n4, "expect_gain": True}]
    for blocks in (b64, n1, n2, n4):
        for bl in blocks:
            for lab, r in zip(bl, ("anchor", "lever", "lever", "anchor")):
                M["kinds"][lab] = r
    # side C (night plan K4): the v18 candidate against the same A legs; rows OLDFORK v18 ...; identity groups per point (adoption rule of section 5: identity PASS)
    cb = lambda pre, ks: [["%s%d-%s" % (pre, k, x) for x in ("A1", "C1", "C2", "A2")] for k in ks]
    c8, c64, cn2, cn4 = cb("s8b", (1, 2)), cb("of64b", range(1, k64 + 1)), cb("ofn2b", (1,)), cb("ofn4b", (1,))
    M["oldfork"] += [{"name": "v18 8K write ms/token", "kind": "write8", "labs": c8, "expect_gain": False}, {"name": "v18 64K write ms/token", "kind": "write64", "labs": c64, "expect_gain": True},
                     {"name": "v18 64K read", "kind": "read64", "labs": c64, "expect_gain": True}, {"name": "v18 32K N2 task", "kind": "taskn", "labs": cn2, "expect_gain": True},
                     {"name": "v18 32K N4 task", "kind": "taskn", "labs": cn4, "expect_gain": True}]
    for blocks in (c8, c64, cn2, cn4):
        for bl in blocks:
            M["kinds"][bl[1]] = M["kinds"][bl[2]] = "lever"
            M["groups"].append({"name": "v18 " + bl[0].rsplit("-", 1)[0], "labels": [bl[0], bl[1], bl[2], bl[3]], "expect": "equal"})
    # lever legs lv-<lever>-<point>-<role>: A = v17, B = A + the lever switch; an ABBA block (abba 1) or a pair; the scorer prints a LEVER row each (raw pair: a report, identity decides)
    # The table text is the argument 7 (lev_table): the legs and this list have one source. IDENT report = the answers may differ (answer rows, no FAIL).
    lever_entries(M, sys.argv[7])
    if sys.argv[8]:      # the T-14 trace leg: a record, the scorer reads the [ink-t14] lines (row T14)
        M["kinds"]["lv-pxcwt-64k-T"] = "lever"
        M["t14"] = ["lv-pxcwt-64k-T"]
    if sys.argv[9] == "1":      # CLKOFF: two ABBA blocks; a missing leg is NO DATA (the offset was not the wanted one), not a fault; the busy clocks and temperatures are a row
        for pt in ("8k", "64k"):
            labs = ["lv-clkoff-%s-%s" % (pt, x) for x in ("A1", "B1", "B2", "A2")]
            for x in labs:
                M["kinds"][x] = "anchor" if "A" in x.rsplit("-", 1)[1] else "lever"
            M["lever"].append({"name": "CLKOFF %s" % pt, "key": "CLKOFF_%s" % pt, "labs": labs, "abba": True, "metric": "write", "nodata_if_missing": True, "clk": True})
            M["groups"].append({"name": "lever CLKOFF %s" % pt, "labels": labs, "expect": "equal"})
if mode == "gate8k":      # a J4-mode job line with the 8K IDENTITY rows only (architect ruling 66 c): the group 8k (ref, unset, v17, alias, dead row) and the strict fault leg; no N2, no S8, no old fork, no lever, no clock leg
    keep = {"8k-ref-1", "8k-unset-1", "8k-v17-1", "8k-alias-1", "8k-dead-1", "fault-strict-1"}
    M["kinds"] = {k: v for k, v in M["kinds"].items() if k in keep}
    M["groups"] = [g for g in M["groups"] if g["name"] == "8k"]
    for k in ("speed", "oldfork", "lever", "t14", "spill"):
        M.pop(k, None)
if mode.startswith("k16"):      # K16: the legs, the identity groups and (order abba) the OLDFORK rows of the library scorer from the ONE plan table (k16_plan)
    M["kinds"], M["groups"] = {}, []
    by = {}
    for ln in [x for x in sys.argv[12].splitlines() if x.strip()]:
        lab, kind, role, pt, slots, grp, cls = (ln.split("|") + [""] * 7)[:7]
        M["kinds"][lab] = kind
        by.setdefault((grp + ("-old" if role == "ref" else ""), pt), []).append((lab, cls))      # ruling (c): never compare an old-binary (ref) key with a one-build key in mode.json groups
    for (grp, pt), v in by.items():
        if len(v) >= 2 and mode != "k16q":
            M["groups"].append({"name": "k16 %s %s" % (grp, pt), "labels": [x[0] for x in v], "expect": "equal" if all(c == "A" for l, c in v if M["kinds"][l] == "lever") else "report"})
    if mode == "k16gate" and any(l.endswith("-A2") for l in M["kinds"]):
        M["oldfork"] = [{"name": nm, "kind": kd, "labs": [["%s-A1" % pt, "%s-B1" % pt, "%s-B2" % pt, "%s-A2" % pt]], "expect_gain": False} for pt, nm, kd in
                        (("8k", "8K write ms/token", "write8"), ("8k", "8K read", "read8"), ("n2", "32K N2 task", "taskn"), ("n4", "32K N4 task", "taskn"), ("64k", "64K write ms/token", "write64"),
                         ("64k", "64K read", "read64"), ("128k", "128K write ms/token", "write64"), ("128k", "128K read", "read64"))]
if mode == "j7":
    L = ["R", "G1", "G2", "t1c-1", "t1c-2", "t1c-3", "L1", "T1", "T2", "U1", "U2", "D1", "D2"]
    M["kinds"] = {"j7-" + x: ("anchor" if x == "R" else "lever") for x in L}
    M["groups"] = [{"name": "j7 identity_off (R = G1)", "labels": ["j7-R", "j7-G1"], "expect": "equal"}, {"name": "j7 repeat G", "labels": ["j7-G1", "j7-G2"], "expect": "equal"},
                   {"name": "j7 trace T1c levels 1 to 3 against G1", "labels": ["j7-G1", "j7-t1c-1", "j7-t1c-2", "j7-t1c-3"], "expect": "equal"},
                   {"name": "j7 repeat T", "labels": ["j7-T1", "j7-T2"], "expect": "equal"}, {"name": "j7 repeat U", "labels": ["j7-U1", "j7-U2"], "expect": "equal"},
                   {"name": "j7 class uqk (U1 against T1: class A)", "labels": ["j7-T1", "j7-U1"], "expect": "equal"}, {"name": "j7 repeat D", "labels": ["j7-D1", "j7-D2"], "expect": "equal"},
                   {"name": "j7 class lbx (L1 against G1)", "labels": ["j7-G1", "j7-L1"], "expect": "report"}, {"name": "j7 class lbxtc (T1 against L1)", "labels": ["j7-L1", "j7-T1"], "expect": "report"},
                   {"name": "j7 class df2g (D1 against T1)", "labels": ["j7-T1", "j7-D1"], "expect": "report"}]
    if sys.argv[10]:      # block 5 lane: one pair (A = G1 form, B = G1 + the lane parts switch)
        for x in ("A", "B"):
            M["kinds"]["j7-lane-" + x] = "anchor" if x == "A" else "lever"
        M["groups"].append({"name": "j7 lane (UQK, lane auto, route cpu)", "labels": ["j7-lane-A", "j7-lane-B"], "expect": "report"})
    if sys.argv[11]:      # block 6: LOWBIT (X9)
        for x in ("A", "B"):
            M["kinds"]["j7-lowbit-" + x] = "anchor" if x == "A" else "lever"
        M["groups"].append({"name": "j7 lowbit (UQK, count:100)", "labels": ["j7-lowbit-A", "j7-lowbit-B"], "expect": "report"})
if mode == "onelane":
    M["route"] = {"8k-cpu-1": "cpu", "64k-cpu-A1": "cpu"}
    M["repeat"] = [["8k-cpu-1", "8k-cpu-2"], ["64k-cpu-B1", "64k-cpu-B2"], ["64k-cpu-t4", "64k-cpu-B1"]]
    M["class"] = [["8k-link-1", "8k-cpu-1"], ["64k-link-A1", "64k-cpu-B1"]]
    M["speed"] = [{"name": "write64", "labs": ["64k-link-A1", "64k-cpu-B1", "64k-cpu-B2", "64k-link-A2"], "kind": "write64"}]
if mode in ("onelane2", "onelane2s", "onelane2x"):
    # the spill points (data): name, label stem, control, ABBA or a pair, speed name. Label form: STEM-link-A1, STEM-cpu-B1, STEM-cpu-B2, STEM-link-A2, STEM-ref.
    # The same stems and counts are in the leg list of the shell case below (a desk check compares the two: README of joblib-next/onelane2).
    PTS = [("8k", True, False, None), ("64k", False, True, "write64")]
    if mode == "onelane2":
        PTS += [("128k", False, True, "write128"), ("n2", False, True, "writeN2"), ("n4", False, True, "writeN4")]
    if mode == "onelane2x":
        PTS = [("128k", False, True, "write128")]
    M["route"], M["repeat"], M["class"], M["speed"], M["spill"], M["kinds"] = {}, [], [], [], [], {}
    for st, ctrl, abba, sp in PTS:
        A1, B1, B2, A2, ref = "%s-link-A1" % st, "%s-cpu-B1" % st, "%s-cpu-B2" % st, "%s-link-A2" % st, "%s-ref" % st
        labs = [A1, B1, B2, A2] if abba else [A1, B1]
        for x in labs:
            M["kinds"][x] = "anchor" if "link" in x else "lever"
        M["route"].update({x: ("link" if "link" in x else "cpu") for x in labs})
        if st != "8k":
            M["kinds"][ref] = "anchor"
            M["class"].append([ref, A1])
        M["class"].append([A1, B1])
        names = []
        if abba:
            M["repeat"] += [[A1, A2], [B1, B2]]
            M["speed"].append({"name": sp, "labs": [A1, B1, B2, A2], "kind": "write64"})
            names.append(sp)
            if st in ("64k", "128k"):
                M["speed"].append({"name": "read" + st[:-1], "labs": [A1, B1, B2, A2], "kind": "read64"})
                names.append("read" + st[:-1])
        M["spill"].append({"name": st, "a": [x for x in labs if "link" in x], "b": [x for x in labs if "cpu" in x], "control": ctrl, "raw": not abba, "speed": names})
    M["pred"] = pred
json.dump(M, open(o, "w"), indent=1)
PY
}
mode_json
case "$MODE" in
  gate8k)      # the switch-off identity line: the first 6 legs of J4 (the 8K identity rows of the gate), nothing else (about 5 legs of 50 s + the fault leg)
    rp_leg 8k-ref-1 anchor ref "$SET8" measure 32768 "$TMO_8K"
    rp_leg 8k-unset-1 lever unset "$SET8" measure 32768 "$TMO_8K"
    rp_leg 8k-v17-1 lever v17 "$SET8" measure 32768 "$TMO_8K"
    if [ -n "$ALIAS_OLD_SW" ]; then rp_leg 8k-alias-1 lever v17 "$SET8" measure 32768 "$TMO_8K" "$ALIAS_OLD_SW"
    else jl_row "alias leg" fault "NO VERDICT" "no ALIAS row in one-alias.txt yet (owed: WP2); the alias leg did not run"; fi
    rp_leg 8k-dead-1 lever v17 "$SET8" measure 32768 "$TMO_8K" "$DEAD_SW"
    rp_leg fault-strict-1 other v17 "$SET8" measure 32768 "$TMO_FAULT" "STRATA_ONE_STRICT=1 $STRICT_BAD_SW" ;;
  gate)
    rp_leg 8k-ref-1 anchor ref "$SET8" measure 32768 "$TMO_8K"
    rp_leg 8k-unset-1 lever unset "$SET8" measure 32768 "$TMO_8K"
    rp_leg 8k-v17-1 lever v17 "$SET8" measure 32768 "$TMO_8K"
    if [ -n "$ALIAS_OLD_SW" ]; then rp_leg 8k-alias-1 lever v17 "$SET8" measure 32768 "$TMO_8K" "$ALIAS_OLD_SW"
    else jl_row "alias leg" fault "NO VERDICT" "no ALIAS row in one-alias.txt yet (owed: WP2); the alias leg did not run"; fi
    rp_leg 8k-dead-1 lever v17 "$SET8" measure 32768 "$TMO_8K" "$DEAD_SW"
    rp_leg fault-strict-1 other v17 "$SET8" measure 32768 "$TMO_FAULT" "STRATA_ONE_STRICT=1 $STRICT_BAD_SW"
    ms_leg n2-ref-1 anchor ref "$TMO_N2"
    ms_leg n2-v17-1 lever v17 "$TMO_N2"
    for k in 1 2 3 4; do   # S8: 4 ABBA blocks of 8K, A = ref, B = v17
      rp_leg "s8b$k-A1" anchor ref "$SET8" measure 32768 "$TMO_8K"; rp_leg "s8b$k-B1" lever v17 "$SET8" measure 32768 "$TMO_8K"
      rp_leg "s8b$k-B2" lever v17 "$SET8" measure 32768 "$TMO_8K"; rp_leg "s8b$k-A2" anchor ref "$SET8" measure 32768 "$TMO_8K"
    done
    # the old-fork rows (BASELINE-OLD-FORK.md): A = ref (old fork, v16), B = v17; ABBA blocks. 64K: OLD_K64 blocks (default 2); N1, N2, N4 at 32K: OLD_KN blocks each (default 2: power table, score.rules.json oldfork.ink.blocks_ref 2).
    for k in $(seq 1 "${OLD_K64:-2}"); do
      rp_leg "of64b$k-A1" anchor ref "$SETL" measure 65536 "$TMO_64K"; rp_leg "of64b$k-B1" lever v17 "$SETL" measure 65536 "$TMO_64K"
      rp_leg "of64b$k-B2" lever v17 "$SETL" measure 65536 "$TMO_64K"; rp_leg "of64b$k-A2" anchor ref "$SETL" measure 65536 "$TMO_64K"
    done
    for n in 1 2 4; do for k in $(seq 1 "${OLD_KN:-2}"); do   # N4 old-fork pair was missing in J4 (BASELINE-OLD-FORK.md 2): the N4 blocks are new; --convs stays 4 [U: the N4 form of ink_ms.py is read on the box]
      MSN=$n ms_leg "ofn${n}b$k-A1" anchor ref "$TMO_N2"; MSN=$n ms_leg "ofn${n}b$k-B1" lever v17 "$TMO_N2"
      MSN=$n ms_leg "ofn${n}b$k-B2" lever v17 "$TMO_N2"; MSN=$n ms_leg "ofn${n}b$k-A2" anchor ref "$TMO_N2"
    done; done
    # side C: the v18 candidate (night plan K4); 2 legs C1 C2 a block, after the A legs of the old-fork blocks (the labels of mode.json)
    for k in 1 2; do rp_leg "s8b$k-C1" lever v18 "$SET8" measure 32768 "$TMO_8K"; rp_leg "s8b$k-C2" lever v18 "$SET8" measure 32768 "$TMO_8K"; done
    for k in $(seq 1 "${OLD_K64:-2}"); do rp_leg "of64b$k-C1" lever v18 "$SETL" measure 65536 "$TMO_64K"; rp_leg "of64b$k-C2" lever v18 "$SETL" measure 65536 "$TMO_64K"; done
    for n in 2 4; do MSN=$n ms_leg "ofn${n}b1-C1" lever v18 "$TMO_N2"; MSN=$n ms_leg "ofn${n}b1-C2" lever v18 "$TMO_N2"; done
    # the lever legs (A = v17, B = A + one switch): decisive points of FABLE-LEVER-GAPS.md; one table (lev_table), the T-14 trace leg, the CLKOFF phases
    lev_run < <(lev_table | lev_filter | w2_plan); t14_run; clkoff_run
    lev_run < <(offsw_table | lev_filter) ;;      # B14: the off-switch groups run after the lever legs (J4 core first)
  abba)
    # the follow-up of a SCREEN-GAIN / SCREEN-LOSS row: one full ABBA block (A1 B1 B2 A2) of each lever of LEV_ABBA_LIST (levers.ink.env, written by screen_next.py); the exit gates are full ABBA
    lev_run < <(lev_table | lev_filter | lev_pick; offsw_table | lev_filter | lev_pick) ;;
  onelane)
    rp_leg 8k-link-1 anchor v17 "$SET8" measure 32768 "$TMO_8K" "$LANE_ON $ROUTE_LINK"
    rp_leg 8k-cpu-1 lever v17 "$SET8" measure 32768 "$TMO_8K" "$LANE_ON $ROUTE_CPU"
    rp_leg 8k-cpu-2 lever v17 "$SET8" measure 32768 "$TMO_8K" "$LANE_ON $ROUTE_CPU"
    rp_leg 64k-link-A1 anchor v17 "$SETL" measure 65536 "$TMO_64K" "$LANE_ON $ROUTE_LINK"
    rp_leg 64k-cpu-B1 lever v17 "$SETL" measure 65536 "$TMO_64K" "$LANE_ON $ROUTE_CPU"
    rp_leg 64k-cpu-B2 lever v17 "$SETL" measure 65536 "$TMO_64K" "$LANE_ON $ROUTE_CPU"
    rp_leg 64k-link-A2 anchor v17 "$SETL" measure 65536 "$TMO_64K" "$LANE_ON $ROUTE_LINK"
    rp_leg 64k-cpu-t4 lever v17 "$SETL" measure 65536 "$TMO_64K" "$LANE_ON $ROUTE_CPU --cpu-threads 4" ;;
  onelane2|onelane2s|onelane2x)
    j6_gate_rows() {   # j6_gate_rows FILE: the checks of the 8K pair that did not pass: each row must be "ROW <name>: ... exit 0" in the score output of the partial folder; prints the failed names, empty = PASS
      local f=$1 r l out=""
      for r in "STATE 8k-link-A1" "STATE 8k-cpu-B1" "SPILL 8k"; do l=$(grep -m1 "^ROW $r:" "$f" 2> /dev/null); [ -n "$l" ] && [ "${l##* exit }" = 0 ] || out="$out [$r]"; done
      printf '%s' "${out# }"
    }
    j6_block1_gate() {   # SMOKE = block 1 of J6 (the 8K pair) as a GATE (architect 30 Nov 02:23): 3 checks that J6 has as rows: CPU path ON through the core (STATE of the lane leg: route counts cpu > 0), the link leg STATE (route link: the
      # switch-off arm), the trace output (SPILL 8k: the T10 / T6 / T8 records of both legs). A failed check STOPS J6 after block 1 (about 2 min, not 39): the legs after it do not run. [U] The check "switch-off identity" needs the engine off arm: not a row of J6.
      if [ "$DRY" = 1 ]; then echo "DRY  j6 gate: after the 8K pair the scorer rows STATE 8k-link-A1, STATE 8k-cpu-B1 and SPILL 8k must be exit 0; a failed row stops J6 (the legs after block 1 do not run)"; return 0; fi
      local f=$OUT/j6-gate.rows bad
      "$JL_PYTHON" -I -B "$JL_DIR/score.py" "$OUT" --verdict --family one-lane > "$f" 2>&1
      bad=$(j6_gate_rows "$f")
      if [ -n "$bad" ]; then jl_row "j6 block 1 gate" fault "NO VERDICT" "the 8K pair failed the check(s): $bad (see j6-gate.rows): J6 stops after block 1; the legs of the later blocks did not run"; return 1; fi
      jl_row "j6 block 1 gate" info "REPORT" "PASS: STATE of both legs and the trace rows of the 8K pair; J6 goes on"; return 0
    }
    # route link = the anchor (A), route cpu = the lever (B); both with the lane on; one v16 reference leg (ref) at each point; ABBA = A1 B1 B2 A2
    abba() {   # abba STEM SETDIR CTX TMO
      rp_leg "$1-link-A1" anchor v17 "$2" measure "$3" "$4" "$LANE_ON $ROUTE_LINK"; rp_leg "$1-cpu-B1" lever v17 "$2" measure "$3" "$4" "$LANE_ON $ROUTE_CPU"
      rp_leg "$1-cpu-B2" lever v17 "$2" measure "$3" "$4" "$LANE_ON $ROUTE_CPU"; rp_leg "$1-link-A2" anchor v17 "$2" measure "$3" "$4" "$LANE_ON $ROUTE_LINK"; }
    msabba() {   # msabba STEM TMO: the N legs (MSN sessions of the 23-request set ink-v1, 32K): ref, then A1 B1 B2 A2
      ms_leg "$1-ref" anchor ref "$2"; ms_leg "$1-link-A1" anchor v17 "$2" "$LANE_ON $ROUTE_LINK"; ms_leg "$1-cpu-B1" lever v17 "$2" "$LANE_ON $ROUTE_CPU"
      ms_leg "$1-cpu-B2" lever v17 "$2" "$LANE_ON $ROUTE_CPU"; ms_leg "$1-link-A2" anchor v17 "$2" "$LANE_ON $ROUTE_LINK"; }
    if [ "$MODE" = onelane2x ]; then   # tail job K10: the 128K block alone
      rp_leg 128k-ref anchor ref "$SET128" measure 131072 "$TMO_128K"
      abba 128k "$SET128" 131072 "$TMO_128K"
    else
    rp_leg 8k-link-A1 anchor v17 "$SET8" measure 32768 "$TMO_8K" "$LANE_ON $ROUTE_LINK"
    rp_leg 8k-cpu-B1 lever v17 "$SET8" measure 32768 "$TMO_8K" "$LANE_ON $ROUTE_CPU"
    J6_STOP=0; j6_block1_gate || J6_STOP=1      # the smoke gate: a failed check of the 8K pair stops J6
    if [ "$J6_STOP" = 0 ]; then
    rp_leg 64k-ref anchor ref "$SETL" measure 65536 "$TMO_64K"
    abba 64k "$SETL" 65536 "$TMO_64K"
    fi
    fi
    if [ "$MODE" = onelane2 ] && [ "${J6_STOP:-0}" = 0 ]; then
      rp_leg 128k-ref anchor ref "$SET128" measure 131072 "$TMO_128K"
      abba 128k "$SET128" 131072 "$TMO_128K"
      MSN=2; msabba n2 "$TMO_N2"
      MSN=4; msabba n4 "$TMO_N4"
      MSN=2
    fi ;;
  j7)
    j7_leg() {   # j7_leg LAB ROLE [EXTRA]: one replay leg at 8K on the GGUF (ctx 16384), kind anchor for the reference leg
      local k=lever; [ "$2" = j7ref ] && k=anchor
      rp_leg "j7-$1" "$k" "$2" "$SET8" measure 16384 "$TMO_8K" ${3:+"$3"}
    }
    j7_cov() {   # j7_cov LAB PATTERN MIN MAX: the count of the records of PATTERN in the .err of the leg: outside MIN..MAX = a FAIL row (class lever)
      [ "$DRY" = 1 ] && return 0
      local n; n=$(cat "$OUT/legs/j7-$1/"*.err 2> /dev/null | grep -c -F -- "$2")
      if [ "$n" -ge "$3" ] && [ "$n" -le "$4" ]; then jl_row "cover $1 $2" info "REPORT" "PASS $n record(s) (want $3 to $4)"; else jl_row "cover $1 $2" lever "FAIL" "$n record(s), want $3 to $4"; fi
    }
    [ "$DRY" = 1 ] && echo "DRY  j7: strata $STRATA_BIN on $J7_GGUF (ctx 16384); blocks 1 identity, 2 trace T1c, 3 decode, 4 drafter, 5 lane (slot), 6 LOWBIT (slot, owed)"
    j7_leg R j7ref;  j7_leg G1 j7;  j7_leg G2 j7                                                 # block 1: identity_off (R = G1), repeat
    for lvl in 1 2 3; do j7_leg "t1c-$lvl" j7 "STRATA_ONE_TRACE=$OUT/legs/j7-t1c-$lvl/t STRATA_ONE_TRACE_LEVEL=$lvl STRATA_ONE_TRACE_LANE=3"; done   # block 2: T1c levels 1 to 3 (J-LEG.T1C.txt)
    j7_leg L1 j7 "$J7_L"; j7_leg T1 j7 "$J7_T"; j7_leg T2 j7 "$J7_T"; j7_leg U1 j7 "$J7_U"; j7_leg U2 j7 "$J7_U"   # block 3: decode, coverage of each type
    j7_leg D1 j7 "$J7_D"; j7_leg D2 j7 "$J7_D"                                                    # block 4: drafter DF2G on the GGUF target
    j7_cov T1 "[ink-lbxtc] RUN" 2 100000; j7_cov T2 "[ink-lbxtc] RUN" 2 100000; j7_cov U1 "[ink-uqk] RUN" 2 100000; j7_cov U2 "[ink-uqk] RUN" 2 100000
    j7_cov D1 "[ink-df2g] LOAD" 1 100000; j7_cov D2 "[ink-df2g] LOAD" 1 100000; j7_cov G1 "[ink-lbx" 0 0; j7_cov U1 "[ink-lbxtc] RUN" 0 0
    jl_pairlane_env_refuse "$J7_LANE $J7_LOWBIT"
    j7_need() {   # j7_need BLOCK SWITCHES: the strata binary must have the key of each switch (the CPU lane and ROUTE=cpu: architect: not checked, the value comes from one_place.hpp:395-403 only); else the block is NO DATA with the missing keys
      [ "$DRY" = 1 ] && return 0
      local w miss=""; for w in $2; do ONE=$STRATA_BIN lev_have "$w" || miss="$miss ${w%%=*}"; done
      [ -z "$miss" ] || { jl_row "j7 block $1" nodata "NO DATA" "the strata binary has no key string of:$miss (no CPU lane or no route cpu in this binary): the legs did not run; not a loss"; return 1; }
    }
    if [ -n "$J7_LANE" ] && j7_need 5 "$J7_LANE"; then j7_leg lane-A j7; j7_leg lane-B j7 "$J7_LANE"      # block 5: the lane on a GGUF IQ model (A = G form, B = A + UQK, lane auto, route cpu)
    elif [ -z "$J7_LANE" ]; then jl_row "j7 block 5 lane" nodata "NO DATA" "LEV_J7_LANE_SW is off: the lane legs did not run; not a loss"; fi
    if [ -n "$J7_LOWBIT" ] && j7_need 6 "$J7_LOWBIT"; then j7_leg lowbit-A j7; j7_leg lowbit-B j7 "$J7_LOWBIT"      # block 6: LOWBIT with a real low-bit copy (X9)
    elif [ -z "$J7_LOWBIT" ]; then jl_row "j7 block 6 lowbit" nodata "NO DATA" "LEV_J7_LOWBIT_SW is off: the LOWBIT legs did not run; not a loss"; fi ;;
  k16gate|k16sba|k16sbb|k16j7|k16aot|k16q|k16bis) k16_run ;;
  rehearse)
    rp_leg rh8k-ref anchor ref "$SET8" measure 32768 "$TMO_8K"
    rp_leg rh64k-ref anchor ref "$SETL" screen 65536 "$TMO_64K"
    ms_leg rhn2-ref anchor ref "$TMO_N2"
    rp_leg rhfault-strict other v17 "$SET8" measure 32768 "$TMO_FAULT" "STRATA_ONE_STRICT=1 $STRICT_BAD_SW"
    rp_leg rh8k-lane lever v17 "$SET8" measure 32768 "$TMO_8K" "$LANE_ON $ROUTE_CPU"
    rp_leg rh64k-lane lever v17 "$SETL" screen 65536 "$TMO_64K" "$LANE_ON $ROUTE_CPU" ;;
  calib-ssd) ssd_run ;;
  calib-pc) for k in link_pinned_gbs link_pageable_gbs ram_roof_gbs ssd_qd1_mbs ssd_qd8_mbs free_2mb_blocks card_capability power_state; do calib_probe "$k"; done
            for v in stage_thp direct_dma io_pcores; do calib_probe "verdict.$v"; done ;;
  calib-pair-ink) calib_route; calib_t10; calib_pair; calib_pairlane
                  for k in lane_rate_pcore lane_rate_ecore route_rate_link route_rate_cpu split_count route_t_link route_t_card route_cpu_open route_cpu_row route_disk; do calib_probe "$k"; done ;;
esac
if [ "$DRY" = 1 ]; then echo "DRY  end: score.py $JL_FAMILY gives the rows and the JOB VERDICT line; MANIFEST.sha256; nothing ran; exit 0"; exit 0; fi
case "$MODE" in calib-*) "$JL_PYTHON" -I -B "$JL_DIR/joblib.py" calib-json "$OUT" "$OUT/probes.tsv" 2> /dev/null || echo "calib.json: not written" ;; esac
[ "$MODE" = rehearse ] && jl_rehearse_end
k16_finish
jl_finish
