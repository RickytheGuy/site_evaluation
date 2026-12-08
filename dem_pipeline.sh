#!/bin/bash
# The all-DEM screening and calibration queue (Ricky, 2026-11-25; FLDPLN screens and flags added 2026-11-30), one step
# at a time. One DEM at a time, in the order given, finishing each before the next (Ricky 2026-12-04; until then every
# DEM's screens ran before any calibration); within a DEM, the fldpln then the kernel screen, then their calibrations:
#   1. the DEM's cache (prepare: every site rebuilt from scratch) and sensitivity screen: 20 Morris trajectories, no
#      rounds for the undecided (--max-trajectories 20, Ricky 2026-11-30: replaying the 11-25 screens without their
#      rounds changed one weak decision in 18 screens and saved 46% of the screen time; ~/scripts/dems/screen_subsample.py);
#      From 2026-12-08 with --early-stop 5 (Ricky): after 5 trajectories, a number already influential is moved no
#      more (switches always 20; ~/scripts/dems/screen_early_stop.md: no decision changed in a replay, ~3% faster);
#   2. each DEM's optimize flags set from its screen by ~/scripts/dems/apply_flags.py, which follows the screen's
#      action column (Ricky's rule: calibrate every candidate but the negligible, except a switch clearly better one
#      way, which is fixed at that value; every candidate stays screened), then its optuna TPE calibration. An entry
#      both mappers use reads optimize: {fldpln: .., kernel: ..}.
# Each calibration first tries the defaults and the screen's best run (--enqueue, one at a time), then runs until the
# best has risen less than 0.01 over 200 trials (at most 1000). From 2026-12-08 (Ricky) it starts with --warm-start:
# every run of the DEM's screen goes into the study as a finished trial (its calibration-site score), so TPE starts
# from the screen's picture of the space instead of 50 random trials; they never count as the best or as trials.
#
# REUSE_SCREENS=DEM=FOLDER[,DEM=FOLDER...] copies that DEM's screens from FOLDER/sensitivity instead of running them
# again (once; the screen step then only reports), for a DEM whose maps the new code doesn't change: e.g. USGS in
# calib_1208, from calib_1204 (identical at all 100 sites; nencarta_relocation/findings.md).
#
# NAME, the campaign, is required: it names the optuna studies and the log of finished steps, so a new campaign (new
# sites, new code, new DEM files) starts afresh:
#   NAME=calib_1201 setsid nohup bash dem_pipeline.sh srtm > /dev/null 2>&1 &
#   NAME=calib_1201 DRY=1 bash dem_pipeline.sh srtm        # what it would run, into dem_pipeline_calib_1201.dry.log
# A screen resumes its study (<results>/sensitivity/<mapper>_<dem>.jsonl), so the queue refuses one left by an earlier
# campaign: move that results folder aside first (e.g. results_srtm -> results_srtm_1125). The 2026-11-25 campaign
# (calib_1125, fldpln screens run by screen_dems.sh) logged to ~/site_evaluation/dem_pipeline.log.
# Logs: each DEM's <results>/pipeline.log, and every step's start and end in ~/site_evaluation/dem_pipeline_$NAME.log.
# A step that stops with an error is started again, up to twice (optuna and the screen resume where they were). Started
# again, the script skips every step the campaign's log says finished (exit 0).
set -u
NAME=${NAME:?set NAME, the campaign: NAME=calib_1201 bash dem_pipeline.sh DEM...}
DRY=${DRY:-}
cd ~/scripts   # never ~: the ~/curve2flood folder shadows the package
TOOLS=~/scripts/dems
MAIN=~/site_evaluation/dem_pipeline_$NAME${DRY:+.dry}.log
[ -n "$DRY" ] && rm -f "$MAIN"
SE="conda run --no-capture-output -n flood site-eval"
PY="conda run --no-capture-output -n flood python"

where() {
  case $1 in
    fabdem) s=~/site_evaluation/settings.yaml; r=~/site_evaluation/results ;;
    *)      s=~/site_evaluation/settings_$1.yaml; r=~/site_evaluation/results_$1 ;;
  esac
  log=$r/pipeline.log
  [ -n "$DRY" ] || mkdir -p "$r"   # a new campaign's folder: the steps append to its pipeline.log
}

note() {
  if [ -n "$DRY" ]; then echo "=== $(date '+%F %T') $*" >> "$MAIN"
  else echo "=== $(date '+%F %T') $*" | tee -a "$log" >> "$MAIN"; fi
}

# step DEM LABEL CMD...: run CMD, up to 3 tries, unless the campaign's log says it already finished
step() {
  local dem=$1 label=$2 rc=1
  shift 2
  if grep -q "^=== .* $dem: $label done (exit 0)$" "$MAIN" 2>/dev/null; then return 0; fi
  if [ -n "$DRY" ]; then
    note "$dem: $label (try 1)"; echo "    $*" >> "$MAIN"; note "$dem: $label done (exit 0)"; return 0
  fi
  for try in 1 2 3; do
    note "$dem: $label (try $try)"
    "$@" >> "$log" 2>&1
    rc=$?
    [ "$rc" -eq 0 ] && break
    note "$dem: $label stopped (exit $rc)"
  done
  note "$dem: $label done (exit $rc)"
  return $rc
}

prepare() {   # SETTINGS MAPPER: the cache, failing when any site fails (site-eval prepare exits 0 even then), so step tries
  # again: on 2026-12-04 three USGS sites failed on a connection reset reading ESA WorldCover from S3
  $SE -s "$1" prepare --mapper "$2" || return
  ! tail -n 3 "$log" | grep -q '^prepared .*; failed:' || return 3
}

fresh_screen() {   # DEM MAPPER: refuse a screen study an earlier campaign left (the screen would resume it)
  local f=$r/sensitivity/${2}_${1}.jsonl
  if [ -e "$f" ] && ! grep -q -E "^=== .* $1: $2 screen (\(try|reused)" "$MAIN" 2>/dev/null; then
    note "$1: $2 screen refused: $f is from an earlier campaign; move $r aside first"
    return 1
  fi
}

reuse_screen() {   # DEM MAPPER: copy the DEM's screen from the folder REUSE_SCREENS names, if it names one (once)
  local src
  src=$(tr ',' '\n' <<< "${REUSE_SCREENS:-}" | sed -n "s|^$1=||p")
  [ -n "$src" ] || return 0
  grep -q "^=== .* $1: $2 screen reused" "$MAIN" 2>/dev/null && return 0
  [ -e "$src/sensitivity/${2}_${1}.jsonl" ] || { note "$1: $2 screen to reuse not found in $src"; return 1; }
  if [ -z "$DRY" ]; then
    mkdir -p "$r/sensitivity" && cp -n "$src/sensitivity/${2}_${1}"[._]* "$r/sensitivity/" || return 1
  fi
  note "$1: $2 screen reused from $src (REUSE_SCREENS)"
}

flags() {   # DEM MAPPER: the screen's actions into the settings file (backup first)
  local dem=$1 m=$2 label
  where "$dem"
  label="${dem^^} $([ "$m" = kernel ] && echo 'kernel ')screen $(date +%F)"
  grep -q "^=== .* $dem: $m flags done (exit 0)$" "$MAIN" 2>/dev/null || [ -n "$DRY" ] ||
    cp -n "$s" "$TOOLS/settings_$dem.before_${m}_flags_$NAME.yaml"
  step "$dem" "$m flags" $PY $TOOLS/apply_flags.py "$s" "$r/sensitivity/${m}_${dem}_screening.csv" "$label" \
       $([ "$m" = kernel ] && echo --mapper kernel) --write
}

calibrate() {   # DEM MAPPER
  local dem=$1 m=$2 best
  where "$dem"
  if [ -n "$DRY" ]; then best="<the screen's best run: screen_best.py $m $dem>"
  else best=$($PY $TOOLS/screen_best.py "$m" "$dem") || { note "$dem: $m calibration skipped (no screen)"; return 1; }
  fi
  # the two seeds one at a time: with --jobs 3, optuna hands one enqueued trial to several jobs at once
  step "$dem" "$m seeds" $SE -s "$s" optimize optuna --mapper "$m" --name "$NAME" --trials 2 --jobs 1 \
       --enqueue '{}' "$best" &&
  step "$dem" "$m calibration" $SE -s "$s" optimize optuna --mapper "$m" --name "$NAME" --trials 1000 --warm-start
}

for dem in "$@"; do
  where "$dem"
  for m in fldpln kernel; do
    fresh_screen "$dem" "$m" && reuse_screen "$dem" "$m" || continue
    step "$dem" "$m prepare" prepare "$s" "$m" &&
    step "$dem" "$m screen" $SE -s "$s" sensitivity --mapper "$m" --trajectories 20 --max-trajectories 20 --early-stop 5
  done
  for m in fldpln kernel; do
    grep -q "^=== .* $dem: $m screen done (exit 0)$" "$MAIN" 2>/dev/null ||
      { note "$dem: $m flags and calibration skipped (no screen this campaign)"; continue; }
    flags "$dem" "$m" && calibrate "$dem" "$m"
  done
done
where "${@: -1}"
note "all: done"
