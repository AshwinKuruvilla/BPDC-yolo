"""Measure whether output clean-up helps, on the router's own (simulated) output.

Per-class thresholds are tuned on the tuning cache only, then every variant is scored on the
evaluation cache, two ways:
    mAP50-95              - the standard score (all boxes down to conf 0.001)
    P / R / F1 at output  - boxes the router actually returns (conf >= 0.25, or per-class cut-offs)

Usage (with the venv active):
    python cleanup_experiment.py --tune runs/eval/coco_500_seed0.pkl --eval runs/eval/coco_500_seed1_test.pkl
"""

import argparse
import pickle
from pathlib import Path

import numpy as np

from yolo_router import load_config
from yolo_router.cleanup import agnostic_nms, apply_class_thresholds, pr_at, tune_class_thresholds
from yolo_router.evaluate import Scorer
from yolo_router.router import choose_model, features, score


def router_outputs(cache, rcfg):
    """The router's chosen detections per image (conf 0.001), using the config's policy."""
    out = []
    for f in cache["files"]:
        first = cache["dets"][rcfg["first"]][f]
        model = choose_model(score(features(first, rcfg), rcfg), rcfg) or rcfg["first"]
        out.append(cache["dets"][model][f])
    return out


def main():
    parser = argparse.ArgumentParser(description="Does output clean-up help?")
    parser.add_argument("--config", default="mac")
    parser.add_argument("--tune", required=True, help="cache to tune per-class thresholds on")
    parser.add_argument("--eval", required=True, help="separate cache to score on")
    args = parser.parse_args()

    cfg = load_config(args.config)
    rcfg, out_conf = cfg["router"], cfg.get("conf", 0.25)
    tune = pickle.loads(Path(args.tune).read_bytes())
    ev = pickle.loads(Path(args.eval).read_bytes())

    t_dets = router_outputs(tune, rcfg)
    thresholds = tune_class_thresholds(t_dets, [tune["gt"][f] for f in tune["files"]], default=out_conf)
    names = ev["dets"][rcfg["first"]][ev["files"][0]].names
    moved = {names[c]: t for c, t in thresholds.items() if t != out_conf}
    print(f"Per-class thresholds tuned on {Path(args.tune).name}: {len(thresholds)} classes with enough data, "
          f"{len(moved)} moved from {out_conf}")
    print("  e.g.", dict(sorted(moved.items(), key=lambda kv: kv[1])[:6]), "...",
          dict(sorted(moved.items(), key=lambda kv: kv[1])[-4:]))

    dets = router_outputs(ev, rcfg)
    gts = [ev["gt"][f] for f in ev["files"]]
    variants = {
        "router as is": (lambda d: d, lambda d: d.above(out_conf)),
        "+ agnostic NMS 0.7": (lambda d: agnostic_nms(d, 0.7), lambda d: agnostic_nms(d.above(out_conf), 0.7)),
        "+ agnostic NMS 0.5": (lambda d: agnostic_nms(d, 0.5), lambda d: agnostic_nms(d.above(out_conf), 0.5)),
        "+ per-class thresholds": (lambda d: d, lambda d: apply_class_thresholds(d, thresholds, out_conf)),
        "+ both (NMS 0.7)": (lambda d: agnostic_nms(d, 0.7),
                             lambda d: agnostic_nms(apply_class_thresholds(d, thresholds, out_conf), 0.7)),
    }
    print(f"\nScored on {Path(args.eval).name} ({len(dets)} images)")
    print(f"{'variant':<24} {'mAP50-95':>9} | {'output: P':>9} {'R':>6} {'F1':>6} {'boxes':>6}")
    for name, (for_map, for_output) in variants.items():
        sc = Scorer()
        for d, g in zip(dets, gts):
            sc.add(for_map(d), *g)
        pr = pr_at([for_output(d) for d in dets], gts)
        print(f"{name:<24} {sc.result()['map50_95']:>9.3f} | {pr['precision']:>9.3f} {pr['recall']:>6.3f} "
              f"{pr['f1']:>6.3f} {pr['boxes']:>6}")


if __name__ == "__main__":
    main()
