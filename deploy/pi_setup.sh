#!/usr/bin/env bash
# Run on the Raspberry Pi 5 from ~/yolo-router, AFTER the Hailo driver is installed and the Pi rebooted:
#   sudo apt update && sudo apt full-upgrade -y && sudo rpi-eeprom-update -a && sudo reboot
#   Hailo-8L (AI HAT+ 13 TOPS):  sudo apt install hailo-all && sudo reboot
#   Hailo-10H (AI HAT+ 2):       sudo apt install dkms && sudo apt install hailo-h10-all && sudo reboot
# Install only the one for your HAT (the two conflict).
set -euo pipefail
[ "$(uname -m)" = "aarch64" ] || { echo "Run this on the Pi (64-bit OS)"; exit 1; }
hailortcli fw-control identify || { echo "Chip not found: check the HAT, the driver install and the reboot"; exit 1; }
PY=/usr/bin/python3   # the system Python: Hailo's and the camera's libraries are built for it
$PY -c "import hailo_platform" || { echo "Python can't import hailo_platform; check: dpkg -l | grep -i hailo"; exit 1; }
$PY -m venv --system-site-packages .venv
. .venv/bin/activate
pip install -r requirements-pi.txt --extra-index-url https://download.pytorch.org/whl/cpu
# ultralytics also pulls in desktop opencv-python, which needs libGL (absent on Pi OS Lite) and clashes with the
# headless build: keep only the headless one (found on the Pi 2026-12-09).
pip uninstall -y opencv-python opencv-python-headless && pip install opencv-python-headless
python -c "import hailo_platform, ultralytics, cv2; print('environment OK')"
echo "Next: python deploy/preflight.py"
