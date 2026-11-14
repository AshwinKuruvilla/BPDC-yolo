"""A small IoU tracker that remembers what the big model said about each object.

Each track follows one object from frame to frame by box overlap. When the big model runs, its
label and confidence are stored on the matching track and carried forward, so later frames that
only ran the fast model can use the better label (e.g. fast says "cat", big said "dog").

Deliberately simple (greedy IoU matching, no motion model): cheap enough for the Pi's CPU.
"""

from dataclasses import dataclass, field

import numpy as np

from .evaluate import box_iou


@dataclass
class Track:
    tid: int
    box: np.ndarray            # last box (x1, y1, x2, y2)
    cls: int                   # last fast-model class
    conf: float                # last fast-model confidence
    last_seen: int             # frame index
    big_cls: int = -1          # what the big model said (-1 = never seen by it)
    big_conf: float = 0.0
    big_frame: int = -10**9    # frame the big model last saw it
    hits: int = 1
    extra: dict = field(default_factory=dict)


class IoUTracker:
    def __init__(self, match_iou=0.3, max_missing=10):
        self.match_iou = match_iou        # overlap needed to continue a track
        self.max_missing = max_missing    # drop a track after this many frames unseen
        self.tracks = []
        self._next = 0

    def _match(self, boxes):
        """Greedy one-to-one matching of boxes to tracks, best overlap first. Returns {box_index: track}."""
        if not self.tracks or len(boxes) == 0:
            return {}
        iou = box_iou(boxes, np.stack([t.box for t in self.tracks]))
        pairs = sorted(((iou[i, j], i, j) for i, j in zip(*np.nonzero(iou >= self.match_iou))), reverse=True)
        used_b, used_t, out = set(), set(), {}
        for _, i, j in pairs:
            if i not in used_b and j not in used_t:
                out[i] = self.tracks[j]
                used_b.add(i), used_t.add(j)
        return out

    def update(self, dets, frame, from_big=False):
        """Feed one frame's detections. Returns a list: the track for each detection (same order)."""
        matched = self._match(dets.xyxy)
        out = []
        for i in range(len(dets)):
            t = matched.get(i)
            if t is None:
                t = Track(self._next, dets.xyxy[i].copy(), int(dets.cls[i]), float(dets.conf[i]), frame)
                self._next += 1
                self.tracks.append(t)
            else:
                t.box, t.last_seen, t.hits = dets.xyxy[i].copy(), frame, t.hits + 1
                t.cls, t.conf = int(dets.cls[i]), float(dets.conf[i])
            if from_big:
                t.big_cls, t.big_conf, t.big_frame = int(dets.cls[i]), float(dets.conf[i]), frame
            out.append(t)
        self.tracks = [t for t in self.tracks if frame - t.last_seen <= self.max_missing]
        return out
