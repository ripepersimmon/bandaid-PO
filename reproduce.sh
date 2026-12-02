#!/usr/bin/env bash
# Rebuilds every panel the manuscript uses from the WRDS export, then out/adv_results.log (adv_report.sh).
# Environment: WRDS_DATA (the export, README.md), NLSHRINK_RSCRIPT (R with nlshrink, for DCC-NL),
# JOBS (parallel processes, default 4; each needs one core and a few GB), PY (default below).
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=${PY:-"uv run --with numpy,scipy,scikit-learn,cvxpy,pandas,matplotlib python -I"}
JOBS=${JOBS:-4}
mkdir -p data out

run() {                                     # lines "command tag" from stdin, JOBS at a time; log out/<command>_<tag>.log
  while read -r c t; do
    while [ "$(jobs -rp | wc -l)" -ge "$JOBS" ]; do sleep 2; done
    $PY wrds_run.py "$c" "$t" > "out/${c}_$t.log" 2>&1 || echo "FAIL $c $t" &
  done
  wait
}

MAIN="WSP_mcap100 WKR_mcap100 WEU"                   # Tables 1-3, C.1, C.2, B.1 (top 100 by market value, EuroStoxx 50)
RAND="$(echo WSP_n100s{0..9} WKR_n100s{0..9})"       # Table B.2 (100 names drawn at random each month)

$PY adv.py check x || exit 1
$PY wrds_run.py prep || exit 1                       # -> data/wrds_{SP,EU,KR}.pkl
$PY wrds_run.py prepsize || exit 1                   # -> data/wrds_{SP,KR}_size.pkl
for t in $MAIN $RAND; do echo build "$t"; done | run
{ for t in $MAIN; do for c in fr gsc gp comp win; do echo "$c" "$t"; done; done
  for t in $RAND; do echo fr "$t"; done; } | run
for t in $MAIN; do echo wto "$t"; done | run         # turnover; checks its returns against the fr and comp files
bash adv_report.sh
