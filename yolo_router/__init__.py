"""yolo_router: picks which YOLO26 model to run per image/frame to balance accuracy and cost.

Layout:
    detections.py  - the standard result format every backend returns
    backends.py    - the detect() interface: Ultralytics (.pt, Mac) and Hailo (.hef, Pi) backends
    config.py      - loads the per-machine settings from configs/*.yaml
"""

from .backends import Detector, HailoBackend, UltralyticsBackend, make_detector
from .config import load_config
from .detections import Detections

__all__ = ["Detections", "Detector", "UltralyticsBackend", "HailoBackend", "make_detector", "load_config"]
