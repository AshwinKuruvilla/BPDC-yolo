#!/usr/bin/env bash
# Run on the lab's x86_64 Linux PC, in a Python environment with ultralytics 8.4.189 and Hailo's Dataflow
# Compiler v5.x installed (wheel from hailo.ai/developer-zone). Needs about 5 GB RAM for the calibration images alone.
#   bash deploy/lab_export.sh path/to/calib [s l m n]
set -euo pipefail
CALIB="${1:?usage: lab_export.sh path/to/calib [sizes]}"; shift || true
SIZES=("$@"); [ ${#SIZES[@]} -eq 0 ] && SIZES=(s l m n)
[ "$(uname -s)-$(uname -m)" = "Linux-x86_64" ] || { echo "Needs an x86_64 Linux PC (this is $(uname -s)-$(uname -m))"; exit 1; }
python -c "import hailo_sdk_client" || { echo "Hailo Dataflow Compiler is not installed here"; exit 1; }
CALIB="$(cd "$CALIB" && pwd)"
sed "1i path: $CALIB" "$CALIB/calib.yaml" > "$CALIB/calib_abs.yaml"
mkdir -p models
for m in "${SIZES[@]}"; do
  echo "== yolo26$m"
  if yolo export model="yolo26$m.pt" format=hailo name=hailo10h data="$CALIB/calib_abs.yaml" imgsz=640; then
    rm -rf "models/yolo26${m}_hailo_model"; mv "yolo26${m}_hailo_model" models/
    grep -q "hailo_arch: hailo10h" "models/yolo26${m}_hailo_model/metadata.yaml" || { echo "WRONG CHIP"; exit 1; }
  else
    echo "!! yolo26$m did not compile; continuing with the others"
  fi
done
echo "Copy to the Pi:  scp -r models <user>@<pi>:~/yolo-router/"
