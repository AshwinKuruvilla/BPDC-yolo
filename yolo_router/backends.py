"""The detect() interface. The router only ever calls detector.detect(image, model) and gets a
Detections back, so moving from the Mac to the Raspberry Pi means swapping the backend, not
rewriting the router.

    Mac:  UltralyticsBackend  - runs .pt files with PyTorch on the M1 GPU (device="mps")
    Pi:   HailoBackend        - runs *_hailo_model folders on the Hailo-8L or -10H (untested on hardware)
"""

import time
from abc import ABC, abstractmethod

import cv2
import numpy as np

from .detections import Detections


def shrink(image, imgsz):
    """Resize so the long side is imgsz (the size YOLO works at anyway), done once on the CPU.
    Returns (small_image, factor) where original_coords = small_coords * factor.
    Uses the same interpolation as Ultralytics' own letterbox, so the model sees the same pixels."""
    h, w = image.shape[:2]
    r = imgsz / max(h, w)
    if r >= 1:
        return image, 1.0
    small = cv2.resize(image, (round(w * r), round(h * r)), interpolation=cv2.INTER_LINEAR)
    return small, w / small.shape[1]


def best_device():
    """"mps" on an Apple GPU, otherwise "cpu" (the Pi)."""
    import torch
    return "mps" if torch.backends.mps.is_available() else "cpu"


class Detector(ABC):
    """Base class every backend follows."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.model_files = cfg["models"]          # short name -> file, e.g. {"n": "yolo26n.pt"}

    @abstractmethod
    def detect(self, image, model, conf=None):
        """Run `model` (a short name like "n") on `image` (a BGR numpy array, as from cv2.imread)
        and return Detections. conf overrides the config's default confidence threshold."""

    @abstractmethod
    def warmup(self, model):
        """Load the model and run it once so one-off setup cost doesn't land on real frames."""


class UltralyticsBackend(Detector):
    """Runs Ultralytics .pt models with PyTorch. Used on the Mac."""

    def __init__(self, cfg):
        super().__init__(cfg)
        self.device = cfg.get("device", "cpu")
        self.imgsz = cfg.get("imgsz", 640)
        self.default_conf = cfg.get("conf", 0.25)
        self.iou = cfg.get("iou", 0.7)
        self._loaded = {}                         # models stay in memory once used

    def _model(self, name):
        if name not in self._loaded:
            from ultralytics import YOLO
            self._loaded[name] = YOLO(self.model_files[name])
        return self._loaded[name]

    def _sync(self):
        # The Apple GPU runs work asynchronously, so a timer can stop before the work is done
        # (this is what made Ultralytics' own timing under-report). Waiting here makes the clock honest.
        if self.device == "mps":
            import torch
            torch.mps.synchronize()

    def detect(self, image, model, conf=None):
        m = self._model(model)
        start = time.perf_counter()
        r = m.predict(image, device=self.device, imgsz=self.imgsz,
                      conf=self.default_conf if conf is None else conf,
                      iou=self.iou, verbose=False)[0]
        self._sync()
        b = r.boxes
        dets = Detections(
            xyxy=b.xyxy.cpu().numpy().astype(np.float32),
            conf=b.conf.cpu().numpy().astype(np.float32),
            cls=b.cls.cpu().numpy().astype(int),
            names=r.names,
            model=model,
            ms=0.0,
            image_shape=tuple(r.orig_shape),
        )
        dets.ms = (time.perf_counter() - start) * 1000  # includes pre/post-processing: the real cost
        return dets

    def warmup(self, model):
        self.detect(np.zeros((640, 640, 3), dtype=np.uint8), model)


class HailoBackend(UltralyticsBackend):
    """Raspberry Pi 5 + Hailo AI HAT (chip set by the config's hailo_arch: hailo8l for the AI HAT+ 13 TOPS,
    hailo10h for the AI HAT+ 2). Loads *_hailo_model folders compiled on an x86 Linux PC
    and runs them on one shared chip connection (see hailo_backend.py). Not yet run on real hardware."""

    def __init__(self, cfg):
        super().__init__(cfg)
        self.device = "cpu"                       # Ultralytics' pre/post-processing; the model runs on the chip
        from .hailo_backend import install
        install(cfg.get("hailo_arch", "hailo8l"))

    def _model(self, name):
        if name not in self._loaded:
            from pathlib import Path

            from ultralytics import YOLO
            path = Path(self.model_files[name]).expanduser()
            if not path.is_dir() or not path.name.endswith("_hailo_model"):
                raise FileNotFoundError(f"Model {name!r}: expected a *_hailo_model folder at {path}")
            self._loaded[name] = YOLO(str(path), task="detect")
        return self._loaded[name]


class CachedBackend(Detector):
    """Replays detections saved by evaluate_models.py / cache_video.py, so the live router code can be
    simulated quickly on saved frames. `image` is the frame/file key, not pixels. Reported ms is the
    time measured when the cache was made."""

    def __init__(self, cfg, cache):
        super().__init__(cfg)
        self.cache = cache

    def detect(self, image, model, conf=None):
        d = self.cache["dets"][model][image]
        return d.above(self.cfg.get("conf", 0.25) if conf is None else conf)

    def warmup(self, model):
        pass


BACKENDS = {"ultralytics": UltralyticsBackend, "hailo": HailoBackend}


def make_detector(cfg):
    """Build the backend named in the config (cfg["backend"])."""
    return BACKENDS[cfg["backend"]](cfg)
