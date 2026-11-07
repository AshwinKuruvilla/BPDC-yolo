"""The standard result format. Every backend returns a Detections, so the router never sees
Ultralytics- or Hailo-specific objects."""

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Detections:
    xyxy: np.ndarray        # (N, 4) float32 box corners in original-image pixels: x1, y1, x2, y2
    conf: np.ndarray        # (N,) float32 confidences, 0-1
    cls: np.ndarray         # (N,) int class ids (COCO: 0 = person, 16 = dog, ...)
    names: dict             # class id -> name
    model: str              # which model produced this, e.g. "n"
    ms: float               # real wall-clock time for detect(), in milliseconds
    image_shape: tuple      # (height, width) of the original image
    extra: dict = field(default_factory=dict)  # room for router bookkeeping later

    def __len__(self):
        return len(self.conf)

    def filter(self, mask):
        """Return a copy keeping only the boxes where mask is True."""
        return Detections(self.xyxy[mask], self.conf[mask], self.cls[mask], self.names,
                          self.model, self.ms, self.image_shape, dict(self.extra))

    def rescaled(self, factor, image_shape):
        """Boxes found on a shrunken copy -> boxes on the original image (multiply by factor)."""
        return Detections(self.xyxy * factor, self.conf, self.cls, self.names, self.model, self.ms,
                          tuple(image_shape), dict(self.extra))

    def above(self, conf):
        """Keep boxes with confidence >= conf."""
        return self.filter(self.conf >= conf)

    def summary(self):
        """Human-readable counts, e.g. '3 person, 1 dog'."""
        if len(self) == 0:
            return "nothing"
        ids, counts = np.unique(self.cls, return_counts=True)
        return ", ".join(f"{c} {self.names[int(i)]}" for i, c in zip(ids, counts))
