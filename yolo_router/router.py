"""The router: run nano first, measure how unsure it is, and escalate to a bigger model if needed.

    image -> nano -> uncertainty score -> score < every threshold?  keep nano's result
                                       -> otherwise run the model of the highest level reached

The same features()/score() functions are used live (Router.route) and in offline tuning
(tune_router.py works on cached detections), so tuned numbers describe the live behaviour.
Everything tunable comes from the config's `router:` section.
"""

import time

import numpy as np

from .backends import shrink
from .evaluate import box_iou

# Candidate ways to turn nano's output into one "how unsure is it?" number.
# tune_router.py tries each one and keeps whichever reaches the accuracy target most cheaply.
SCORES = {
    # count of middling-confidence boxes (0.25-0.5): nano saw something but isn't sure
    "mid": lambda f: f["n_mid"],
    # middling boxes plus half-weight for weak ones (0.1-0.25)
    "mid_low": lambda f: f["n_mid"] + 0.5 * f["n_low"],
    # share of nano's boxes that are uncertain, from 0 (all sure) to 1 (none sure)
    "unsure_frac": lambda f: (f["n_mid"] + f["n_low"]) / (f["n_sure"] + f["n_mid"] + f["n_low"] + 1),
    # many small objects predicts that nano will miss things
    "small": lambda f: f["n_small"],
    # a mix of all the warning signs, including the same spot getting two different labels
    # uncertainty of every box, weighted by how rare its class is (needs router.class_weights in the config)
    "rare_unsure": lambda f: f["rare_unsure"],
    "combined": lambda f: f["n_mid"] + 0.5 * f["n_low"] + 0.5 * f["n_small"] + 2 * f["n_cross"],
}


# Confidence bands used by the uncertainty score. Overridable in the config's router.bands, because
# compiling for the Hailo chip shifts confidences.
BANDS = {"sure": 0.5, "mid": 0.25, "low": 0.1}


def bands(cfg):
    return {**BANDS, **cfg.get("bands", {})}


_WEIGHTS = {}


def class_weights(cfg):
    """Per-class importance from the JSON named in router.class_weights, or None."""
    name = cfg.get("class_weights")
    if not name:
        return None
    if name not in _WEIGHTS:
        import json

        from .config import CONFIG_DIR
        _WEIGHTS[name] = np.array(json.loads((CONFIG_DIR / name).read_text())["weights"])
    return _WEIGHTS[name]


def features(dets, cfg):
    """Warning signs from the first model's detections. Cheap numpy only: this runs on the Pi's CPU."""
    c = dets.conf
    b = bands(cfg)
    sure, mid, low = c >= b["sure"], (c >= b["mid"]) & (c < b["sure"]), (c >= b["low"]) & (c < b["mid"])
    kept = c >= b["mid"]
    h, w = dets.image_shape
    area = (dets.xyxy[:, 2] - dets.xyxy[:, 0]) * (dets.xyxy[:, 3] - dets.xyxy[:, 1]) / (h * w)
    n_small = int(((area < cfg.get("small_area", 0.003)) & kept).sum())   # ~32x32 px in a 640x480 image
    # pairs of fairly-confident boxes on nearly the same spot with different classes (dog + cat)
    xy, cl = dets.xyxy[kept], dets.cls[kept]
    iou = np.triu(box_iou(xy, xy), 1)
    n_cross = int(((iou > cfg.get("cross_iou", 0.6)) & (cl[:, None] != cl[None, :])).sum())
    out = {"n_sure": int(sure.sum()), "n_mid": int(mid.sum()), "n_low": int(low.sum()),
           "n_small": n_small, "n_cross": n_cross,
           "max_conf": float(c.max()) if len(c) else 0.0}
    # c*(1-c) is largest at confidence 0.5 and near 0 when sure either way; weighted by class rarity.
    w = class_weights(cfg)
    k = c >= b["low"]
    cc = c[k].astype(float)
    out["rare_unsure"] = float((w[dets.cls[k]] * cc * (1 - cc)).sum()) if w is not None else 0.0
    # Extra descriptors for the learned score (router v2); still cheap numpy.
    c10 = c[c >= 0.1]
    for lo in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9):      # confidence histogram
        out[f"h{int(lo * 10)}"] = int(((c10 >= lo) & (c10 < lo + 0.1)).sum())
    out["sum_unsure"] = float(c10[c10 < 0.5].sum())               # total weight of unsure guesses
    out["mean_top5"] = float(np.sort(c)[::-1][:5].mean()) if len(c) else 0.0
    out["n_classes"] = int(len(np.unique(dets.cls[kept]))) if kept.any() else 0
    out["mean_area"] = float(area[kept].mean()) if kept.any() else 0.0
    out["min_area"] = float(area[kept].min()) if kept.any() else 0.0
    return out


_LEARNED = {}


def learned_score(feats, path):
    """Router v2: a linear model, trained by train_router_v2.py, predicting how much the bigger model
    would improve this image. Loaded once from JSON (weights + feature scaling)."""
    if path not in _LEARNED:
        import json
        _LEARNED[path] = json.loads(open(path).read())
    m = _LEARNED[path]
    x = np.array([feats[k] for k in m["features"]], dtype=float)
    return float(((x - np.array(m["mean"])) / np.array(m["std"])) @ np.array(m["coef"]) + m["intercept"])


def score(feats, cfg):
    if cfg["score"] == "rare_unsure" and not cfg.get("class_weights"):
        raise ValueError("score rare_unsure needs router.class_weights in the config")
    if cfg["score"] == "learned":
        return learned_score(feats, cfg["learned_path"])
    return SCORES[cfg["score"]](feats)


def choose_model(s, cfg):
    """levels: list of {threshold, model}, low to high. Return the model of the highest level the
    score reaches, or None to keep the first model's result."""
    chosen = None
    for level in cfg["levels"]:
        if s >= level["threshold"]:
            chosen = level["model"]
    return chosen


class Router:
    def __init__(self, cfg, detector):
        self.rcfg = cfg["router"]
        self.detector = detector
        self.log = []   # one entry per image: score, decision, time; for tuning and a learned router later

    def _first_conf(self, conf):
        low = bands(self.rcfg)["low"]
        return low if conf is None else min(low, conf)

    def warmup(self):
        """Load and run every model the router might use, so loading time never lands on a real image."""
        for model in [self.rcfg["first"]] + [lvl["model"] for lvl in self.rcfg["levels"]]:
            self.detector.warmup(model)

    def route(self, image, conf=None):
        start = time.perf_counter()
        first = self.rcfg["first"]
        orig_shape, factor = image.shape[:2], 1.0
        if self.rcfg.get("shrink_once", False):
            # Resize to YOLO's working size once, so an escalated image isn't resized again by the second model.
            image, factor = shrink(image, self.detector.cfg.get("imgsz", 640))
        dets = self.detector.detect(image, first, conf=self._first_conf(conf))
        feats = features(dets, self.rcfg)
        s = score(feats, self.rcfg)
        model = choose_model(s, self.rcfg)
        if model is not None:
            dets = self.detector.detect(image, model, conf=conf)
        elif conf is not None:
            dets = dets.above(conf)
        else:
            dets = dets.above(self.detector.cfg.get("conf", 0.25))
        if factor != 1.0:
            dets = dets.rescaled(factor, orig_shape)
        total_ms = (time.perf_counter() - start) * 1000
        dets.extra.update({"score": s, "escalated_to": model, "router_ms": total_ms, "features": feats})
        self.log.append({"score": s, "escalated_to": model, "ms": total_ms, **feats})
        return dets

    def route_batch(self, images, conf=None):
        """Same decisions as route(), for a batch of photos, but grouped to avoid switching models.

        Switching between models costs time (on the Mac, s ran ~27% slower right after another model).
        So: run the first model on every image, then each escalation model once over all images that
        need it. Measured on 400 COCO images: 69.8 ms/image vs 76.5 one-at-a-time and 89.9 always-m.
        Only for photos: video frames need an answer immediately, so they can't wait for a batch."""
        start = time.perf_counter()
        first, rc = self.rcfg["first"], self.rcfg
        results, plans = [], []
        for img in images:                                   # pass 1: first model on everything
            dets = self.detector.detect(img, first, conf=self._first_conf(conf))
            feats = features(dets, rc)
            s = score(feats, rc)
            results.append(dets)
            plans.append((choose_model(s, rc), s, feats))
        for model in dict.fromkeys(m for m, _, _ in plans if m):   # pass 2: one pass per escalation model
            for i, (m, _, _) in enumerate(plans):
                if m == model:
                    results[i] = self.detector.detect(images[i], model, conf=conf)
        out_conf = conf if conf is not None else self.detector.cfg.get("conf", 0.25)
        per_image_ms = (time.perf_counter() - start) * 1000 / max(len(images), 1)
        for i, (m, s, feats) in enumerate(plans):
            if m is None:
                results[i] = results[i].above(out_conf)
            results[i].extra.update({"score": s, "escalated_to": m, "router_ms": per_image_ms, "features": feats})
            self.log.append({"score": s, "escalated_to": m, "ms": per_image_ms, **feats})
        return results
