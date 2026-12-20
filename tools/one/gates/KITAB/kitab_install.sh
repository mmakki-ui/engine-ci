#!/bin/bash
# kitab_install.sh VER (unit KIT-AB). Desk side, in WSL; CPU only, no card. It puts the kit of this folder in a NEW box folder
# /data/apps/one-engine/kitab-VER (no overwrite), with 2 byte copies of the kit of record ds-smoke-b7: kit-smoke (unchanged) and
# kit-smoke-t (the same plus the 2 read-trace rows, for the warm run only; form of box-steps-14dec-dsstream/s1_setup.sh).
set -eu
H=$(cd "$(dirname "$0")" && pwd); VER=${1:?VER}
F=/data/apps/one-engine/kitab-$VER
O="-o BatchMode=yes -o ConnectTimeout=20"
FILES="kitab_job.sh kitab_legs.sh kitab_drop.py kitab_score.py u0ds_tee.py dsv41_warm_once5.py sess_caps2.json"
ST=$(mktemp -d); trap 'rm -rf "$ST"' EXIT
# dsv41_warm_once5.py and sess_caps2.json are the files of tools/one/gates/G17P/kit2 (no copy of them in the repo)
for f in $FILES; do
  if [ -f "$H/$f" ]; then cp "$H/$f" "$ST/"; elif [ -f "$H/../G17P/kit2/$f" ]; then cp "$H/../G17P/kit2/$f" "$ST/"; else echo "missing $f"; exit 1; fi
done
( cd "$ST" && sha256sum $FILES )
ssh $O box "bash -s -- $F" <<'EOS'
set -eu
F=$1
ls ~/bench/TIMED* >/dev/null 2>&1 && { echo "TIMED present: stop"; exit 100; }
[ -e "$F" ] && { echo "refused: $F exists"; exit 101; }
mkdir "$F"
EOS
( cd "$ST" && scp -q $O $FILES box:$F/ )
ssh $O box "bash -s -- $F" <<'EOS'
set -eu
F=$1; K=/data/apps/inkling2/ds-smoke-b7
( cd "$K" && sha256sum -c --quiet KIT.sha256 ) || { echo "the kit of record fails KIT.sha256"; exit 1; }
for k in kit-smoke kit-smoke-t; do
  mkdir "$F/$k"
  for f in KIT.sha256 adopted-set.dsv41.smoke.env ds-record.json ds_dp_sum.py ds_k17_key.sh ds_keyparse.sh ds_s13b_check.py ds_smoke_job.sh mk_side.sh; do cp -p "$K/$f" "$F/$k/"; done
done
S=$F/kit-smoke-t/adopted-set.dsv41.smoke.env
printf '\n# unit KIT-AB (14 Dec 2026): the warm run keeps one read trace (CORE-REDESIGN section 6.1, unit U0-DS)\nDS4_READ_TRACE=1\nDS4_READ_TRACE_OUT={p}.read-trace.tsv\n' >> "$S"
NEW=$(cd "$F/kit-smoke-t" && sha256sum -b adopted-set.dsv41.smoke.env)
sed -i "s|^.* \*adopted-set.dsv41.smoke.env\$|$NEW|" "$F/kit-smoke-t/KIT.sha256"
( cd "$F/kit-smoke" && sha256sum -c --quiet KIT.sha256 ) && echo "kit-smoke KIT.sha256 ok"
( cd "$F/kit-smoke-t" && sha256sum -c --quiet KIT.sha256 ) && echo "kit-smoke-t KIT.sha256 ok"
diff "$F/kit-smoke/adopted-set.dsv41.smoke.env" "$F/kit-smoke-t/adopted-set.dsv41.smoke.env" || true
( cd "$F" && chmod 555 kitab_job.sh && chmod 444 kitab_legs.sh kitab_drop.py kitab_score.py u0ds_tee.py dsv41_warm_once5.py sess_caps2.json && sha256sum kitab_job.sh kitab_legs.sh kitab_drop.py kitab_score.py u0ds_tee.py dsv41_warm_once5.py sess_caps2.json > LEG.sha256 && sha256sum -c --quiet LEG.sha256 ) && echo "LEG.sha256 ok"
bash -n "$F/kitab_job.sh" && bash -n "$F/kitab_legs.sh" && echo "bash -n ok"
python3 -c 'import ast,sys; [ast.parse(open(p).read()) for p in sys.argv[1:]]' "$F/kitab_drop.py" "$F/kitab_score.py" "$F/u0ds_tee.py" && echo "python parse ok"
INK_DRY=1 bash "$F/kitab_job.sh" kitab-dry a dsv41-one-y-u0ds dsv41-one-y-u0ds
EOS
echo "installed $F"
