#!/bin/bash
# Rebuild each DEM's FLDPLN cache, then run its sensitivity screen, one DEM after another.
#   bash screen_dems.sh gem15 fabdem usgs ...        (log: <results>/screen.log)
# A screen that stops with an error (a worker crash ends it with BrokenProcessPool) is started again, up to twice:
# the study resumes, so only the runs in flight are lost.
set -u
cd ~/scripts   # never ~: the ~/curve2flood folder shadows the package
for dem in "$@"; do
  case $dem in
    fabdem) s=~/site_evaluation/settings.yaml; r=~/site_evaluation/results ;;
    *)      s=~/site_evaluation/settings_$dem.yaml; r=~/site_evaluation/results_$dem ;;
  esac
  mkdir -p "$r"; log=$r/screen.log
  echo "=== $(date '+%F %T') $dem: prepare" >> "$log"
  conda run --no-capture-output -n flood site-eval -s "$s" prepare --mapper fldpln >> "$log" 2>&1
  for try in 1 2 3; do
    echo "=== $(date '+%F %T') $dem: sensitivity (try $try)" >> "$log"
    conda run --no-capture-output -n flood site-eval -s "$s" sensitivity --mapper fldpln >> "$log" 2>&1
    rc=$?
    [ "$rc" -eq 0 ] && break
    echo "=== $(date '+%F %T') $dem: sensitivity stopped (exit $rc)" >> "$log"
  done
  echo "=== $(date '+%F %T') $dem: done (exit $rc)" >> "$log"
done
