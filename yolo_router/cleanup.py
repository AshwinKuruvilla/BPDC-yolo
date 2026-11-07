"""Output clean-up applied after the router has picked its result.

    agnostic_nms       - remove heavily overlapping boxes even when their classes differ
                         (one corgi reported as both "dog" and "cat"): keep the most confident.
    apply_class_thresholds / tune_class_thresholds
                       - a separate confidence cut-off per class instead of one global value.
"""

import numpy as np

from .evaluate import box_iou, match


def agnostic_nms(dets, iou=0.7):
    """Greedy NMS across all classes: walk boxes from most to least confident and drop any box that
    overlaps an already-kept box by more than `iou`, whatever its class."""
    if len(dets) < 2:
        return dets
    order = np.argsort(-dets.conf)
    overlaps = box_iou(dets.xyxy[order], dets.xyxy[order])
    keep = np.ones(len(order), dtype=bool)
    for i in range(len(order)):
        if keep[i]:
            keep[i + 1:] &= overlaps[i, i + 1:] <= iou
    mask = np.zeros(len(dets), dtype=bool)
    mask[order[keep]] = True
    return dets.filter(mask)


def apply_class_thresholds(dets, thresholds, default=0.25):
    """Keep a box if its confidence clears its class's threshold (or `default` for unlisted classes)."""
    cut = np.array([thresholds.get(int(c), default) for c in dets.cls], dtype=np.float32)
    return dets.filter(dets.conf >= cut)


def tune_class_thresholds(dets_list, gts, candidates=np.arange(0.10, 0.71, 0.05), min_objects=30, default=0.25):
    """Per class, pick the confidence cut-off that maximises F1 (at IoU 0.5) on these images.
    Classes with fewer than `min_objects` labelled objects keep `default` (too little data to tune)."""
    tp, conf, cls, gt_cls = [], [], [], []
    for d, (g_xyxy, g_cls) in zip(dets_list, gts):
        d = d.above(candidates.min())
        tp.append(match(d.xyxy, d.cls, d.conf, g_xyxy, g_cls)[:, 0])
        conf.append(d.conf), cls.append(d.cls), gt_cls.append(g_cls)
    tp, conf, cls, gt_cls = map(np.concatenate, (tp, conf, cls, gt_cls))
    thresholds = {}
    for c in np.unique(gt_cls):
        n_gt = int((gt_cls == c).sum())
        if n_gt < min_objects:
            continue
        best, best_f1 = default, -1.0
        for t in candidates:
            sel = (cls == c) & (conf >= t)
            hits = tp[sel].sum()
            p = hits / max(sel.sum(), 1)
            r = hits / n_gt
            f1 = 2 * p * r / max(p + r, 1e-9)
            if f1 > best_f1:
                best, best_f1 = float(round(t, 2)), f1
        thresholds[int(c)] = best
    return thresholds


def pr_at(dets_list, gts):
    """Precision, recall and F1 of the boxes as given (no further threshold), at IoU 0.5.
    This is 'what a user sees', unlike mAP, which scores all boxes down to very low confidence."""
    hits = n_pred = n_gt = 0
    for d, (g_xyxy, g_cls) in zip(dets_list, gts):
        hits += int(match(d.xyxy, d.cls, d.conf, g_xyxy, g_cls)[:, 0].sum())
        n_pred += len(d)
        n_gt += len(g_cls)
    p, r = hits / max(n_pred, 1), hits / max(n_gt, 1)
    return {"precision": p, "recall": r, "f1": 2 * p * r / max(p + r, 1e-9), "boxes": n_pred}
