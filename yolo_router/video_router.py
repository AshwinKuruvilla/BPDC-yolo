"""Video router: a fast model on every frame, a big model when the time budget allows, tracking in between.

    every frame:  fast model (e.g. s)  ->  uncertainty score  ->  update tracks
    time budget:  each frame earns budget_ms (66.7 ms at 15 FPS) and pays what it actually cost;
                  the saving builds up "credit"
    big model:    runs on a frame when (score >= trigger OR it hasn't run for refresh_frames) AND the
                  credit covers its cost. That frame takes longer, but the AVERAGE stays within budget
                  and the lag behind the live stream stays bounded (max_credit caps how much can build up)
    tracking:     the big model's labels are stored on the tracked objects and reused for carry_frames,
                  so a later fast-only frame that says "cat" for the corgi is corrected to "dog".

Option 2 of the design (big model on some frames, synchronously). Option 3 (big model in a background
thread) depends on whether the hardware can run two models at once; see the README.
"""

import time

import numpy as np

from .router import bands, features, score as uncertainty
from .tracking import IoUTracker


class VideoRouter:
    def __init__(self, cfg, detector):
        v = cfg["video_router"]
        self.cfg, self.v, self.detector = cfg, v, detector
        self.fast, self.big = v["fast"], v["big"]
        self.budget_ms = 1000.0 / cfg["profiles"]["video"]["target_fps"]
        self.costs = cfg.get("costs_ms") or {}
        # Expected cost of the big model: from the config, else measured once in warmup().
        self.big_cost = self.v.get("big_cost_estimate", self.costs.get(self.big))
        self.out_conf = cfg.get("conf", 0.25)
        self.track_conf = v.get("track_conf", 0.25)
        self.score_cfg = {**cfg["router"], "score": v.get("score", "mid_low")}
        self.reset()

    def reset(self):
        self.tracker = IoUTracker(self.v.get("match_iou", 0.3), self.v.get("max_missing", 10))
        self.credit = 0.0
        self.lag = 0.0                  # how far behind the live stream we are, in ms
        self.frame = 0
        self.last_big = -10**9
        self.log = []

    def _cost(self, dets):
        # "measured": real time of this call (live use). "config": the config's cost table (planning/tests).
        return dets.ms if self.v.get("time_source", "measured") == "measured" else self.costs[dets.model]

    def warmup(self):
        for m in (self.fast, self.big):
            self.detector.warmup(m)
        if self.big_cost is None:
            blank = np.zeros((720, 1280, 3), dtype=np.uint8)
            self.big_cost = float(np.median([self.detector.detect(blank, self.big).ms for _ in range(5)]))

    def step(self, image, out_conf=None):
        out_conf = self.out_conf if out_conf is None else out_conf
        start = time.perf_counter()
        f = self.frame
        fast = self.detector.detect(image, self.fast, conf=min(bands(self.score_cfg)["low"], out_conf))
        spent = self._cost(fast)
        self.credit += self.budget_ms - spent
        s = uncertainty(features(fast, self.score_cfg), self.score_cfg)
        due = (f - self.last_big) >= self.v.get("refresh_frames", 10**9)
        want = s >= self.v.get("trigger", float("inf")) or due
        big_cost = self.costs[self.big] if self.v.get("time_source", "measured") != "measured" else self.big_cost
        if big_cost is None:
            raise RuntimeError("No cost known for the big model: call warmup() first or fill costs_ms")
        ran_big = False
        if want and self.credit >= big_cost:
            dets = self.detector.detect(image, self.big, conf=out_conf)
            c = self._cost(dets)
            self.credit -= c
            spent += c
            self.tracker.update(dets.above(self.track_conf), f, from_big=True)
            self.last_big, ran_big = f, True
        else:
            dets = fast.above(out_conf)
            dets = self._correct(dets, f)
        self.credit = min(self.credit, self.v.get("max_credit_ms", big_cost))
        self.lag = max(0.0, self.lag + spent - self.budget_ms)
        wall = (time.perf_counter() - start) * 1000
        self.log.append({"frame": f, "score": s, "big": ran_big, "spent_ms": spent, "lag_ms": self.lag,
                         "credit_ms": self.credit, "wall_ms": wall})
        dets.extra.update({"score": s, "ran_big": ran_big, "spent_ms": spent, "lag_ms": self.lag})
        self.frame += 1
        return dets

    def _correct(self, dets, f):
        """Apply the big model's remembered labels to fast-model boxes on tracked objects."""
        carry = self.v.get("carry_frames", 0)
        sure = dets.conf >= self.track_conf
        idx = np.flatnonzero(sure)
        if len(idx) == 0:
            return dets
        tracks = self.tracker.update(dets.filter(sure), f)
        if carry <= 0:
            return dets
        cls, conf = dets.cls.copy(), dets.conf.copy()
        for k, t in zip(idx, tracks):
            if t.big_cls >= 0 and f - t.big_frame <= carry:
                cls[k] = t.big_cls
                conf[k] = max(conf[k], t.big_conf)
        out = dets.filter(np.ones(len(dets), dtype=bool))
        out.cls, out.conf = cls, conf
        return out
