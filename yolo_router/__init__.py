"""yolo_router: picks which YOLO26 model to run per image/frame to balance accuracy and cost.

Layout:
    detections.py  - the standard result format every backend returns
    backends.py    - the detect() interface: Ultralytics (.pt, Mac) and Hailo (.hef, Pi) backends
    config.py      - loads the per-machine settings from configs/*.yaml
"""

import os

# Ultralytics sets OMP_NUM_THREADS=1 on import (to save CPU during training) unless it is already set,
# which silently limits PyTorch to ONE core for detection (found 2026-12-10: Pi 5 ran s at 747 ms
# instead of 425 ms). Use every core unless the user set it. Must run before torch/ultralytics load.
os.environ.setdefault("OMP_NUM_THREADS", str(os.cpu_count() or 1))

from .backends import Detector, HailoBackend, UltralyticsBackend, make_detector
from .config import load_config
from .detections import Detections

__all__ = ["Detections", "Detector", "UltralyticsBackend", "HailoBackend", "make_detector", "load_config"]
