"""Accuracy scoring for any Detections, so we can score fixed models AND the router's own output.

Matches Ultralytics' validator: predictions are matched to ground-truth boxes greedily (most
confident first) at 10 IoU thresholds 0.50-0.95, then Ultralytics' ap_per_class turns that into
precision, recall, mAP50 and mAP50-95.

Ground truth can come from COCO JSON (val2017) or YOLO-format .txt labels (coco128).
"""

import json
from pathlib import Path

import numpy as np

IOU_THRESHOLDS = np.linspace(0.5, 0.95, 10)


def box_iou(a, b):
    """IoU between every box in a (M, 4) and every box in b (N, 4), both xyxy. Returns (M, N)."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float32)
    tl = np.maximum(a[:, None, :2], b[None, :, :2])
    br = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.clip(br - tl, 0, None).prod(2)
    area_a = (a[:, 2:] - a[:, :2]).prod(1)
    area_b = (b[:, 2:] - b[:, :2]).prod(1)
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-7)


def match(pred_xyxy, pred_cls, pred_conf, gt_xyxy, gt_cls):
    """For each prediction, whether it is a correct detection at each IoU threshold. Returns (N, 10) bool.
    Same greedy rule as Ultralytics: each ground-truth box can be claimed by only one prediction."""
    order = np.argsort(-pred_conf)
    correct = np.zeros((len(pred_conf), len(IOU_THRESHOLDS)), dtype=bool)
    if len(gt_cls) == 0 or len(pred_conf) == 0:
        return correct
    iou = box_iou(gt_xyxy, pred_xyxy[order]) * (gt_cls[:, None] == pred_cls[order][None, :])
    claimed = np.zeros((len(gt_cls), len(IOU_THRESHOLDS)), dtype=bool)
    for j in np.flatnonzero((iou >= IOU_THRESHOLDS.min()).any(0)):
        available = np.where(claimed, 0, iou[:, j, None])
        k = available.argmax(0)
        ok = available[k, range(len(IOU_THRESHOLDS))] >= IOU_THRESHOLDS
        correct[order[j]] = ok
        claimed[k, range(len(IOU_THRESHOLDS))] |= ok
    return correct


class Scorer:
    """Accumulate predictions vs ground truth over many images, then compute the metrics."""

    def __init__(self):
        self.tp, self.conf, self.pred_cls, self.target_cls = [], [], [], []

    def add(self, dets, gt_xyxy, gt_cls):
        self.tp.append(match(dets.xyxy, dets.cls, dets.conf, gt_xyxy, gt_cls))
        self.conf.append(dets.conf)
        self.pred_cls.append(dets.cls)
        self.target_cls.append(gt_cls)

    def result(self):
        from ultralytics.utils.metrics import ap_per_class
        tp = np.concatenate(self.tp) if self.tp else np.zeros((0, 10), bool)
        out = ap_per_class(tp, np.concatenate(self.conf), np.concatenate(self.pred_cls),
                           np.concatenate(self.target_cls))
        p, r, ap = out[2], out[3], out[5]
        return {"precision": float(p.mean()), "recall": float(r.mean()),
                "map50": float(ap[:, 0].mean()), "map50_95": float(ap.mean())}


def pseudo_labels(cache, ref="x", conf=0.5):
    """Return a copy of an evaluation cache whose 'ground truth' is the reference model's confident boxes.

    For images with no human labels (video frames, the professor's images): the score then measures
    how closely something matches what the big model would have said, not the truth. It can't see the
    reference model's own mistakes, and the reference model itself is left out of comparisons."""
    out = dict(cache)
    out["gt"] = {}
    for f in cache["files"]:
        d = cache["dets"][ref][f].above(conf)
        out["gt"][f] = (d.xyxy.copy(), d.cls.copy())
    out["pseudo"] = {"ref": ref, "conf": conf}
    return out


def load_coco_json(json_path):
    """COCO-format ground truth -> {file_name: (xyxy array, class array)} with classes 0-79.
    COCO's category ids run 1-90 with gaps; sorting them gives the same 0-79 order YOLO uses.
    'Crowd' boxes (one box around a whole crowd) are skipped, as Ultralytics' converter does."""
    data = json.loads(Path(json_path).read_text())
    cat_ids = sorted(c["id"] for c in data["categories"])
    to80 = {cid: i for i, cid in enumerate(cat_ids)}
    names = {to80[c["id"]]: c["name"] for c in data["categories"]}
    files = {im["id"]: im["file_name"] for im in data["images"]}
    gt = {f: ([], []) for f in files.values()}
    for a in data["annotations"]:
        if a.get("iscrowd", 0):
            continue
        x, y, w, h = a["bbox"]
        boxes, classes = gt[files[a["image_id"]]]
        boxes.append([x, y, x + w, y + h])
        classes.append(to80[a["category_id"]])
    gt = {f: (np.array(b, dtype=np.float32).reshape(-1, 4), np.array(c, dtype=int)) for f, (b, c) in gt.items()}
    return gt, names


# Pascal VOC's 20 classes -> YOLO's COCO class ids. Every VOC class exists in COCO.
VOC_TO_COCO = {"person": 0, "bicycle": 1, "car": 2, "motorbike": 3, "aeroplane": 4, "bus": 5, "train": 6,
               "boat": 8, "bird": 14, "cat": 15, "dog": 16, "horse": 17, "sheep": 18, "cow": 19,
               "bottle": 39, "chair": 56, "sofa": 57, "pottedplant": 58, "diningtable": 60, "tvmonitor": 62}


def load_voc(annotations_dir, files):
    """Pascal VOC XML annotations -> {file_name: (xyxy, cls)} with COCO class ids.
    Objects marked 'difficult' are left out, as in VOC's own evaluation (a model box on one then counts
    as a false alarm here, slightly stricter than official VOC scoring, equally for every model).
    mAP is only computed over classes present in the labels, so detections of COCO classes VOC never
    labels (cups, phones, ...) are ignored rather than counted as wrong."""
    import xml.etree.ElementTree as ET
    gt = {}
    for f in files:
        root = ET.parse(Path(annotations_dir) / (Path(f).stem + ".xml")).getroot()
        boxes, classes = [], []
        for obj in root.iter("object"):
            if int(obj.findtext("difficult", "0")):
                continue
            b = obj.find("bndbox")
            # VOC pixel coordinates start at 1
            boxes.append([float(b.findtext(k)) - (1 if k in ("xmin", "ymin") else 0)
                          for k in ("xmin", "ymin", "xmax", "ymax")])
            classes.append(VOC_TO_COCO[obj.findtext("name").strip()])
        gt[f] = (np.array(boxes, dtype=np.float32).reshape(-1, 4), np.array(classes, dtype=int))
    return gt


def load_yolo_labels(images_dir, labels_dir, image_shapes):
    """YOLO-format labels (class cx cy w h, normalised 0-1) -> {file_name: (xyxy, cls)} in pixels.
    image_shapes: {file_name: (height, width)}."""
    gt = {}
    for name, (h, w) in image_shapes.items():
        lbl = Path(labels_dir) / (Path(name).stem + ".txt")
        rows = np.loadtxt(lbl, ndmin=2) if lbl.exists() and lbl.stat().st_size else np.zeros((0, 5))
        cls = rows[:, 0].astype(int)
        cx, cy, bw, bh = rows[:, 1] * w, rows[:, 2] * h, rows[:, 3] * w, rows[:, 4] * h
        gt[name] = (np.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], 1).astype(np.float32), cls)
    return gt
