"""Detection-accuracy metrics (group A of docs/metrics_plan.md) from cached detections + ground truth.

Two families:
  * COCO-style (like pycocotools' COCOeval, re-implemented here so no extra package is needed on the Pi):
    AP, AP50, AP75, AP small/medium/large, AR@1/10/100, AR small/medium/large, per-class AP.
    Differences from pycocotools: object size uses the box area (COCO uses the mask area), and crowd
    regions are not used. Fine for comparing models and platforms; not an official COCO number.
  * Operating-point metrics at the working confidence (what a user actually sees): precision, recall,
    F1, error types (duplicate / wrong class / badly placed / background), misses, box tightness,
    confusion pairs, counting error, per-image F1, calibration (ECE), and a confidence sweep.
The project's main number (Ultralytics-style mAP50-95, as in final_check.py) is computed separately by
yolo_router.evaluate.Scorer; both are reported.
"""

import numpy as np

from ..evaluate import IOU_THRESHOLDS as T, box_iou

AREAS = {"all": (0.0, 1e10), "small": (0.0, 32.0 ** 2), "medium": (32.0 ** 2, 96.0 ** 2), "large": (96.0 ** 2, 1e10)}
R101 = np.linspace(0, 1, 101)
NC = 80


def _area(b):
    return (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]) if len(b) else np.zeros(0)


def match_image(xyxy, conf, cls, gt_xyxy, gt_cls, area_rng=(0.0, 1e10), max_det=100):
    """COCOeval-style matching for one image and one object-size range.
    Returns (records, npos): records = dict of arrays over kept predictions (cls, conf, tp[N,10],
    ign[N,10], rank within image+class, iou of the IoU-0.5 match), npos = {class: non-ignored GT count}."""
    lo, hi = area_rng
    gign = (_area(gt_xyxy) < lo) | (_area(gt_xyxy) > hi)
    rec = {k: [] for k in ("cls", "conf", "tp", "ign", "rank", "iou50")}
    npos = {}
    for c in np.union1d(np.unique(cls), np.unique(gt_cls)):
        gi = np.flatnonzero(gt_cls == c)
        npos[int(c)] = int((~gign[gi]).sum())
        pi = np.flatnonzero(cls == c)
        if len(pi) == 0:
            continue
        order = pi[np.argsort(-conf[pi], kind="stable")][:max_det]
        P = len(order)
        tp = np.zeros((P, len(T)), bool)
        ign = np.zeros((P, len(T)), bool)
        iou50 = np.zeros(P, np.float32)
        if len(gi):
            gord = gi[np.argsort(gign[gi], kind="stable")]          # non-ignored GT first, as COCOeval
            g_ig = gign[gord]
            iou = box_iou(xyxy[order], gt_xyxy[gord])
            best = iou.max(1)
            for ti, t in enumerate(T):
                taken = np.zeros(len(gord), bool)
                for p in np.flatnonzero(best >= t):
                    row = iou[p]
                    cand = (~taken) & (row >= t)
                    good = cand & ~g_ig
                    if good.any():
                        g = np.flatnonzero(good)[row[good].argmax()]
                        tp[p, ti] = True
                    elif cand.any():
                        g = np.flatnonzero(cand)[row[cand].argmax()]
                        ign[p, ti] = True
                    else:
                        continue
                    taken[g] = True
                    if ti == 0:
                        iou50[p] = row[g]
        pa = _area(xyxy[order])
        ign |= (~tp) & ((pa < lo) | (pa > hi))[:, None]
        rec["cls"].append(np.full(P, c, int))
        rec["conf"].append(conf[order].astype(np.float32))
        rec["tp"].append(tp)
        rec["ign"].append(ign)
        rec["rank"].append(np.arange(P))
        rec["iou50"].append(iou50)
    return rec, npos


def _concat(recs):
    out = {}
    for k in ("cls", "conf", "tp", "ign", "rank", "iou50"):
        parts = [x for r in recs for x in r[k]]
        if parts:
            out[k] = np.concatenate(parts)
        else:
            out[k] = np.zeros((0, len(T)), bool) if k in ("tp", "ign") else np.zeros(0)
    return out


def coco_ap(rec, npos, max_det=100):
    """Per-class, per-IoU-threshold AP and recall (101-point interpolation, like COCOeval).
    Returns ap[80,10] and ar[80,10] with NaN for classes that have no ground truth."""
    ap = np.full((NC, len(T)), np.nan)
    ar = np.full((NC, len(T)), np.nan)
    for c, n in npos.items():
        if n == 0:
            continue
        m = (rec["cls"] == c) & (rec["rank"] < max_det)
        conf, tp, ig = rec["conf"][m], rec["tp"][m], rec["ign"][m]
        order = np.argsort(-conf, kind="mergesort")
        tp, ig = tp[order], ig[order]
        for ti in range(len(T)):
            keep = ~ig[:, ti]
            hits = tp[keep, ti]
            if len(hits) == 0:
                ap[c, ti] = ar[c, ti] = 0.0
                continue
            ctp = np.cumsum(hits)
            rc = ctp / n
            pr = ctp / np.arange(1, len(hits) + 1)
            pr = np.maximum.accumulate(pr[::-1])[::-1]
            inds = np.searchsorted(rc, R101, side="left")
            q = np.zeros(len(R101))
            ok = inds < len(pr)
            q[ok] = pr[inds[ok]]
            ap[c, ti] = q.mean()
            ar[c, ti] = rc[-1]
    return ap, ar


def coco_metrics(dets, files, gt):
    """COCO-style summary for one model on one image set. dets: {file: Detections}, gt: {file: (xyxy, cls)}."""
    out, per_class = {}, None
    for name, rng in AREAS.items():
        recs, npos = [], {}
        for f in files:
            d = dets[f]
            r, n = match_image(d.xyxy, d.conf, d.cls, *gt[f], area_rng=rng)
            recs.append(r)
            for c, k in n.items():
                npos[c] = npos.get(c, 0) + k
        rec = _concat(recs)
        ap, ar = coco_ap(rec, npos, 100)
        if name == "all":
            out["AP"] = float(np.nanmean(ap))
            out["AP50"] = float(np.nanmean(ap[:, 0]))
            out["AP75"] = float(np.nanmean(ap[:, 5]))
            out["AR100"] = float(np.nanmean(ar))
            for k in (1, 10):
                out[f"AR{k}"] = float(np.nanmean(coco_ap(rec, npos, k)[1]))
            per_class = {int(c): float(np.nanmean(ap[c])) for c in range(NC) if not np.isnan(ap[c]).all()}
        else:
            out[f"AP_{name}"] = float(np.nanmean(ap)) if not np.isnan(ap).all() else None
            out[f"AR_{name}"] = float(np.nanmean(ar)) if not np.isnan(ar).all() else None
    out["per_class_AP"] = per_class
    return out


def operating_point(dets, files, gt, op=0.25, sweep=np.round(np.arange(0.05, 0.96, 0.05), 2)):
    """What a user sees at confidence >= op: P/R/F1, error types, misses, IoU, confusion, counting,
    per-image F1; plus a confidence sweep and calibration (ECE) over boxes with conf >= 0.05."""
    n_img = len(files)
    tp_n = fp_n = fn_n = 0
    errs = {"duplicate": 0, "wrong_class": 0, "localization": 0, "background": 0}
    miss_by_size = {"small": 0, "medium": 0, "large": 0}
    gt_by_size = {"small": 0, "medium": 0, "large": 0}
    ious, confusion, count_abs, count_exact, img_f1 = [], {}, [], 0, []
    sw_conf, sw_tp, n_gt_total = [], [], 0
    for f in files:
        d = dets[f]
        g_xy, g_cls = gt[f]
        n_gt_total += len(g_cls)
        ga = _area(g_xy)
        sizes = np.where(ga < 32 ** 2, "small", np.where(ga < 96 ** 2, "medium", "large"))
        for s in sizes:
            gt_by_size[s] += 1
        # greedy, class-aware matching at IoU 0.5, most confident first (TP status of a box never depends
        # on lower-confidence boxes, so one pass serves every threshold in the sweep)
        keep = d.conf >= 0.05
        order = np.flatnonzero(keep)[np.argsort(-d.conf[keep], kind="stable")]
        xy, cf, cl = d.xyxy[order], d.conf[order], d.cls[order]
        iou = box_iou(xy, g_xy) if len(g_xy) and len(xy) else np.zeros((len(xy), len(g_xy)))
        taken = np.zeros(len(g_cls), bool)
        is_tp = np.zeros(len(xy), bool)
        for p in range(len(xy)):
            same = (g_cls == cl[p])
            cand = same & ~taken & (iou[p] >= 0.5) if len(g_cls) else np.zeros(0, bool)
            if cand.any():
                g = np.flatnonzero(cand)[iou[p][cand].argmax()]
                taken[g] = is_tp[p] = True
                if cf[p] >= op:
                    ious.append(float(iou[p, g]))
            elif cf[p] >= op:
                s_iou = (iou[p] * same).max() if len(g_cls) else 0.0
                o_iou = (iou[p] * ~same).max() if len(g_cls) else 0.0
                if s_iou >= 0.5:
                    errs["duplicate"] += 1
                elif o_iou >= 0.5:
                    errs["wrong_class"] += 1
                    k = f"{int(g_cls[(iou[p] * ~same).argmax()])}->{int(cl[p])}"
                    confusion[k] = confusion.get(k, 0) + 1
                elif s_iou >= 0.1:
                    errs["localization"] += 1
                else:
                    errs["background"] += 1
        sw_conf.append(cf)
        sw_tp.append(is_tp)
        # operating point: GT found by a box with conf >= op?
        found = np.zeros(len(g_cls), bool)
        taken2 = np.zeros(len(g_cls), bool)
        for p in np.flatnonzero(cf >= op):
            cand = (g_cls == cl[p]) & ~taken2 & (iou[p] >= 0.5) if len(g_cls) else np.zeros(0, bool)
            if cand.any():
                g = np.flatnonzero(cand)[iou[p][cand].argmax()]
                taken2[g] = found[g] = True
        t_img = int((is_tp & (cf >= op)).sum())
        p_img = int((cf >= op).sum())
        tp_n += t_img
        fp_n += p_img - t_img
        fn_n += int((~found).sum())
        for s in np.unique(sizes[~found]) if len(g_cls) else []:
            miss_by_size[s] += int((sizes[~found] == s).sum())
        if len(g_cls) or p_img:
            pr = t_img / p_img if p_img else 0.0
            rc = t_img / len(g_cls) if len(g_cls) else 0.0
            img_f1.append(2 * pr * rc / (pr + rc) if pr + rc else 0.0)
        # counting per class
        pc = np.bincount(cl[cf >= op], minlength=NC)
        gc = np.bincount(g_cls, minlength=NC) if len(g_cls) else np.zeros(NC, int)
        diff = int(np.abs(pc - gc).sum())
        count_abs.append(diff)
        count_exact += diff == 0
    P = tp_n / max(tp_n + fp_n, 1)
    R = tp_n / max(tp_n + fn_n, 1)
    conf_all, tp_all = np.concatenate(sw_conf), np.concatenate(sw_tp)
    sweep_rows = []
    for t in sweep:
        k = conf_all >= t
        tp_t = int(tp_all[k].sum())
        p_t = tp_t / max(int(k.sum()), 1)
        r_t = tp_t / max(n_gt_total, 1)
        sweep_rows.append({"conf": float(t), "precision": p_t, "recall": r_t,
                           "f1": 2 * p_t * r_t / (p_t + r_t) if p_t + r_t else 0.0})
    best = max(sweep_rows, key=lambda r: r["f1"])
    # calibration: is a 0.8-confidence box right 80% of the time? 10 equal-width bins over [0, 1]
    bins = np.minimum((conf_all * 10).astype(int), 9)
    rel, ece = [], 0.0
    for b in range(10):
        k = bins == b
        if k.any():
            acc, mc = float(tp_all[k].mean()), float(conf_all[k].mean())
            ece += k.mean() * abs(acc - mc)
            rel.append({"bin": f"{b / 10:.1f}-{(b + 1) / 10:.1f}", "n": int(k.sum()), "mean_conf": mc, "accuracy": acc})
    img_f1 = np.array(img_f1) if img_f1 else np.zeros(1)
    top_conf = sorted(confusion.items(), key=lambda kv: -kv[1])[:15]
    return {
        "conf": op, "precision": P, "recall": R, "f1": 2 * P * R / (P + R) if P + R else 0.0,
        "boxes_per_image": (tp_n + fp_n) / n_img,
        "false_alarms_per_image": fp_n / n_img, "misses_per_image": fn_n / n_img,
        "error_types": errs,
        "error_types_per_image": {k: v / n_img for k, v in errs.items()},
        "duplicate_rate": errs["duplicate"] / max(tp_n + fp_n, 1),
        "wrong_class_rate": errs["wrong_class"] / max(tp_n + fp_n, 1),
        "miss_rate_by_size": {s: miss_by_size[s] / gt_by_size[s] if gt_by_size[s] else None for s in miss_by_size},
        "mean_iou_correct": float(np.mean(ious)) if ious else None,
        "confusion_top": [{"true": int(k.split("->")[0]), "pred": int(k.split("->")[1]), "n": v} for k, v in top_conf],
        "count_abs_error_per_image": float(np.mean(count_abs)),
        "count_exact_images": count_exact / n_img,
        "image_f1": {"mean": float(img_f1.mean()), "p10": float(np.percentile(img_f1, 10)),
                     "p25": float(np.percentile(img_f1, 25)), "median": float(np.median(img_f1)),
                     "p75": float(np.percentile(img_f1, 75)), "perfect": float((img_f1 == 1).mean()),
                     "zero": float((img_f1 == 0).mean())},
        "sweep": sweep_rows, "best_f1": best,
        "ece": float(ece), "reliability": rel,
    }


def ultralytics_map(dets, files, gt):
    """The project's main numbers (same as final_check.py / evaluate_models.py)."""
    from ..evaluate import Scorer
    s = Scorer()
    for f in files:
        s.add(dets[f], *gt[f])
    return s.result()


def describe_dataset(files, gt, shapes):
    """Group L: what the image set looks like."""
    n_obj = np.array([len(gt[f][1]) for f in files])
    areas = np.concatenate([_area(gt[f][0]) for f in files]) if files else np.zeros(0)
    cls = np.concatenate([gt[f][1] for f in files]) if files else np.zeros(0, int)
    ids, cnt = np.unique(cls, return_counts=True)
    top = sorted(zip(ids.tolist(), cnt.tolist()), key=lambda x: -x[1])[:10]
    hw = np.array([shapes[f] for f in files])
    return {
        "images": len(files), "objects": int(n_obj.sum()),
        "objects_per_image": {"mean": float(n_obj.mean()), "median": float(np.median(n_obj)), "max": int(n_obj.max()),
                              "empty_images": int((n_obj == 0).sum())},
        "size_mix": {"small": float((areas < 32 ** 2).mean()), "medium": float(((areas >= 32 ** 2) & (areas < 96 ** 2)).mean()),
                     "large": float((areas >= 96 ** 2).mean())} if len(areas) else None,
        "classes_present": int(len(ids)), "top_classes": [{"cls": int(c), "n": int(n)} for c, n in top],
        "resolution": {"median_h": float(np.median(hw[:, 0])), "median_w": float(np.median(hw[:, 1])),
                       "min_side": int(hw.min()), "max_side": int(hw.max())},
    }


def full_accuracy(dets, files, gt, op=0.25):
    """Everything in group A for one model on one labelled image set."""
    return {"ultralytics": ultralytics_map(dets, files, gt), "coco": coco_metrics(dets, files, gt),
            "operating": operating_point(dets, files, gt, op)}


def consistency(dets, ref, files, op=0.25):
    """Group B: how closely this platform's boxes match a reference platform's (e.g. the Mac's), same
    images, boxes with conf >= op. Greedy one-to-one matching at IoU >= 0.5 with the same class."""
    matched = n_this = n_ref = 0
    dconf, ious = [], []
    for f in files:
        a, b = dets[f].above(op), ref[f].above(op)
        n_this += len(a)
        n_ref += len(b)
        if not len(a) or not len(b):
            continue
        iou = box_iou(a.xyxy, b.xyxy) * (a.cls[:, None] == b.cls[None, :])
        used = np.zeros(len(b), bool)
        for p in np.argsort(-a.conf):
            row = np.where(used, 0, iou[p])
            j = row.argmax()
            if row[j] >= 0.5:
                used[j] = True
                matched += 1
                dconf.append(float(a.conf[p] - b.conf[j]))
                ious.append(float(row[j]))
    dconf = np.array(dconf) if dconf else np.zeros(1)
    return {"boxes_this": n_this, "boxes_ref": n_ref,
            "ref_boxes_reproduced": matched / max(n_ref, 1), "this_boxes_in_ref": matched / max(n_this, 1),
            "conf_shift_mean": float(dconf.mean()), "conf_shift_abs_mean": float(np.abs(dconf).mean()),
            "conf_shift_p05": float(np.percentile(dconf, 5)), "conf_shift_p95": float(np.percentile(dconf, 95)),
            "matched_box_iou_mean": float(np.mean(ious)) if ious else None}
