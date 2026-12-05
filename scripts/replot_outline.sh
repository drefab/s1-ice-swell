#!/bin/bash
# Replot the overview maps of a set of runs with the ice-edge outline (white) and the inner swell
# limit (dashed cyan), without touching the original plots.
# usage: RUNS=runs OUT=plots_outline PY=python scripts/replot_outline.sh [NPAR]
RUNS=${RUNS:-runs}; OUT=${OUT:-plots_outline}; PY=${PY:-python}; N=${1:-8}
for d in $RUNS/*/ $RUNS/*/system2/; do
  [ -f $d/swell_maps.npz ] && [ -f $d/quicklook.npz ] && [ -f $d/tiles.csv ] && echo ${d%/}
done | xargs -P $N -I{} sh -c '
  d={}; rel=${d#'$RUNS'/}; run=${rel%%/*}
  t=$(echo $run | sed -E "s/^(S1[A-D])_([0-9]{4})([0-9]{2})([0-9]{2})T([0-9]{2})([0-9]{2})([0-9]{2})$/\1 IW \2-\3-\4 \5:\6:\7 UTC/")
  case $rel in */system2) t="$t, system 2"; [ -e $d/quicklook.npz ] || ln -s ../quicklook.npz $d/quicklook.npz;; esac
  '$PY' -m s1_ice_swell.replot $d --plots overview --plot-scale 2 --ice-outline --title "$t" --plot-dir '$OUT'/$rel \
     >/dev/null 2>&1 && echo "ok $rel" || echo "FAILED $rel"'
