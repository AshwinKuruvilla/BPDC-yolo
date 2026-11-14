"""Score fixed models (always-n, always-s, ...) on labelled data and cache every detection.

The cache (runs/eval/<dataset>_<N>.pkl) keeps each model's raw detections and real ms for every
image, so router policies can later be simulated and tuned offline in seconds instead of
re-running YOLO.

Usage (with the venv active):
    python evaluate_models.py --dataset coco128                      # quick check, 128 images
    python evaluate_models.py --dataset coco --n-images 500          # COCO val2017 subset
    python evaluate_models.py --dataset coco --n-images 5000 --models n m x
    python evaluate_models.py --dataset coco --n-images 2000 --seed 2 --tag final \
        --exclude runs/eval/coco_500_seed0.pkl runs/eval/coco_500_seed1_test.pkl
"""

import argparse
import pickle
import random
import statistics
from pathlib import Path

import cv2

from yolo_router import load_config, make_detector
from yolo_router.evaluate import Scorer, load_coco_json, load_voc, load_yolo_labels

DATASETS = {
    "coco": {"images": "~/datasets/coco/val2017",
             "json": "~/datasets/coco/annotations/instances_val2017.json"},
    "coco128": {"images": "~/datasets/coco128/images/train2017",
                "labels": "~/datasets/coco128/labels/train2017"},
    # Pascal VOC 2007 test: a different source from COCO, never seen by the COCO-trained models
    "voc07": {"images": "~/datasets/voc2007/VOCdevkit/VOC2007/JPEGImages",
              "voc": "~/datasets/voc2007/VOCdevkit/VOC2007/Annotations"},
}
EVAL_CONF = 0.001  # mAP needs (almost) every prediction, like `yolo val`; the router applies its own thresholds


def load_dataset(name, n_images, seed, exclude=()):
    d = {k: Path(v).expanduser() for k, v in DATASETS[name].items()}
    files = sorted(p.name for p in d["images"].iterdir() if p.suffix.lower() in {".jpg", ".png"})
    files = [f for f in files if f not in set(exclude)]
    if n_images and n_images < len(files):
        files = sorted(random.Random(seed).sample(files, n_images))  # fixed seed: same subset every run
    if "json" in d:
        gt, names = load_coco_json(d["json"])
    elif "voc" in d:
        return d["images"], files, load_voc(d["voc"], files), None
    else:
        shapes = {f: cv2.imread(str(d["images"] / f)).shape[:2] for f in files}
        gt, names = load_yolo_labels(d["images"], d["labels"], shapes), None
    return d["images"], files, {f: gt[f] for f in files}, names


def main():
    parser = argparse.ArgumentParser(description="Score fixed models on labelled data.")
    parser.add_argument("--config", default="mac")
    parser.add_argument("--dataset", default="coco", choices=DATASETS)
    parser.add_argument("--n-images", type=int, default=500, help="random subset size (0 = all)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--models", nargs="*", help="short names (default: all in config)")
    parser.add_argument("--exclude", nargs="*", default=[],
                        help="cache .pkl file(s) whose images to leave out (keeps test/final sets separate from tuning)")
    parser.add_argument("--tag", default="", help="extra label for the cache file name, e.g. test")
    args = parser.parse_args()

    cfg = load_config(args.config)
    detector = make_detector(cfg)
    models = args.models or list(cfg["models"])
    exclude = {f for p in args.exclude for f in pickle.loads(Path(p).read_bytes())["files"]}
    img_dir, files, gt, gt_names = load_dataset(args.dataset, args.n_images, args.seed, exclude)

    tag = f"_{args.tag}" if args.tag else ""
    cache_path = Path("runs/eval") / f"{args.dataset}_{len(files)}_seed{args.seed}{tag}.pkl"
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache = pickle.loads(cache_path.read_bytes()) if cache_path.exists() else {"files": files, "gt": gt, "dets": {}}

    print(f"{args.dataset}: {len(files)} images, {sum(len(c) for _, c in gt.values())} labelled objects\n")
    for name in models:
        if name in cache["dets"]:
            print(f"{name}: using cached detections")
            continue
        detector.warmup(name)
        per_image = {}
        for i, f in enumerate(files, 1):
            per_image[f] = detector.detect(cv2.imread(str(img_dir / f)), name, conf=EVAL_CONF)
            if i % 100 == 0:
                print(f"  {name}: {i}/{len(files)}")
        if gt_names and per_image[files[0]].names != gt_names:
            print("  WARNING: model class names differ from dataset class names")
        cache["dets"][name] = per_image
        cache_path.write_bytes(pickle.dumps(cache))  # save after each model, so a crash loses little

    print(f"\n{'model':<6} {'mAP50-95':>9} {'mAP50':>7} {'P':>6} {'R':>6} {'median ms':>10}")
    for name in models:
        scorer = Scorer()
        for f in files:
            scorer.add(cache["dets"][name][f], *gt[f])
        m = scorer.result()
        ms = statistics.median(d.ms for d in cache["dets"][name].values())
        print(f"{name:<6} {m['map50_95']:>9.3f} {m['map50']:>7.3f} {m['precision']:>6.3f} "
              f"{m['recall']:>6.3f} {ms:>10.1f}")
    print(f"\nDetections cached in {cache_path}")


if __name__ == "__main__":
    main()
