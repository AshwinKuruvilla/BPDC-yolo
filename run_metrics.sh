#!/usr/bin/env bash
# Run every measure.py phase in its own process, so one failing phase doesn't stop the rest.
# Usage (venv active):  bash run_metrics.sh mac [extra measure.py options]
#   Pi CPU example:     bash run_metrics.sh pi_cpu --models n s m l --robust-images 100 --robust-models n s --soak-min 15 --ref runs/metrics/mac
# Output: runs/metrics/<config>/ ; failures listed in runs/metrics/<config>/failed.txt
set -u -o pipefail
CONFIG=${1:-mac}; shift || true
OUT=runs/metrics/$CONFIG
mkdir -p "$OUT"
KEEP_AWAKE=""
[ "$(uname)" = "Darwin" ] && KEEP_AWAKE="caffeinate -is"      # stop the Mac sleeping mid-run
PHASES="info idle_baseline bench_detect bench_accuracy router_bench extra_sets consistency speed cold_start imgsz_accuracy router_live robustness video soak summary"
echo "Started $(date)" | tee -a "$OUT/run.log"
for p in $PHASES; do
  if ! $KEEP_AWAKE python measure.py --config "$CONFIG" --phases "$p" "$@" 2>&1 | tee -a "$OUT/run.log"; then
    echo "PHASE $p FAILED $(date)" | tee -a "$OUT/failed.txt"
  fi
done
echo "Finished $(date)" | tee -a "$OUT/run.log"
