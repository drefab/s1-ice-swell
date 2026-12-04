#!/bin/bash
# Batch processing of a list of Sentinel-1 IW GRDH products (one SAFE name per line):
# products read from CDSE S3 (s1_ice_swell.s3), final ice mask, 100-500 m, wavelets (envelope 2,
# band around the tile peaks), up to 2 swell systems (2nd kept only if significant),
# x2 control plots, 80 m quick-look, NetCDF per retained system.
WORK=${WORK:-$HOME/s1-ice-swell-run}      # working folder (outputs, logs, SIC, S3 cache)
PY=${PY:-python}                           # Python with s1_ice_swell installed
LIST=${1:-products.txt}                    # one SAFE name per line
cd "$WORK"
mkdir -p runs_final logs_final sic s3cache
for d in $(grep -o '_IW_GRDH_1SD._[0-9]\{8\}' $LIST | cut -d_ -f5 | sort -u); do
  f=sic/asi-AMSR2-n6250-$d-v5.4.nc
  [ -s $f ] || curl -sf --retry 3 -o $f https://data.seaice.uni-bremen.de/amsr2/asi_daygrid_swath/n6250/netcdf/${d:0:4}/asi-AMSR2-n6250-$d-v5.4.nc \
    || { echo "NO-SIC $d"; rm -f $f; }
done
OPTS="--tile 512 --lmin 100 --lmax 500 --wavelet --wl-envelope 2 --ice-mask auto-xpol --plot-scale 2 --overview-factor 8 --max-systems 2"
NCOPTS="--tile 512 --lmin 100 --lmax 500 --wl-envelope 2"
run() {
  p=$1; b=$(basename $p); name=${b:0:3}_$(echo $b | cut -d_ -f5); d=${name:4:8}; out=runs_final/$name
  [ -f $out/summary.json ] && ls $out/*_swell.nc >/dev/null 2>&1 && { echo "skip $name"; return; }
  s=sic/asi-AMSR2-n6250-$d-v5.4.nc; sopt=""; [ -s $s ] && sopt="--sic $s"
  SECONDS=0
  for attempt in 1 2; do
    local_safe=$($PY -m s1_ice_swell.s3 $p s3cache 2>>logs_final/$name.log) && break
    echo "s3 retry $name" >> logs_final/$name.log; sleep 20
  done
  if [ -z "$local_safe" ] || [ ! -d "$local_safe" ]; then echo "FAILED $name (S3 fetch)"; return; fi
  if $PY -m s1_ice_swell $local_safe -o $out $OPTS $sopt > logs_final/$name.log 2>&1; then
    nsys=1
    $PY -m s1_ice_swell.netcdf $out $NCOPTS >> logs_final/$name.nc.log 2>&1 || echo "NC-FAILED $name"
    if [ -f $out/system2/summary.json ]; then
      nsys=2; $PY -m s1_ice_swell.netcdf $out/system2 $NCOPTS >> logs_final/$name.nc.log 2>&1 || echo "NC-FAILED $name/system2"
    fi
    echo "ok $name ${SECONDS}s systems=$nsys"
  else
    echo "FAILED $name ${SECONDS}s"
  fi
  rm -rf "$local_safe"
}
export -f run; export PY OPTS NCOPTS
xargs -P 7 -n 1 bash -c 'run "$0"' < $LIST
echo ALL DONE
