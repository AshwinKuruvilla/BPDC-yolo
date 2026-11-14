"""Measure the real wall-clock cost of each model on this machine, for the config's costs_ms.

Usage (with the venv active):
    python benchmark.py                          # all models in configs/mac.yaml, on trialpers/
    python benchmark.py --models n m --reps 5
    python benchmark.py --source ~/datasets/coco/val2017 --limit 100 --reps 2
    python benchmark.py --config pi --source some/folder/   # on the Pi later
"""

import argparse
import statistics
from pathlib import Path

import cv2

from yolo_router import load_config, make_detector

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def main():
    parser = argparse.ArgumentParser(description="Measure real per-image cost of each model.")
    parser.add_argument("--config", default="mac", help="config name in configs/ (mac, pi) or a .yaml path")
    parser.add_argument("--source", default="trialpers/", help="folder of images")
    parser.add_argument("--models", nargs="*", help="short names to test (default: all in config)")
    parser.add_argument("--reps", type=int, default=3, help="times to run each image")
    parser.add_argument("--limit", type=int, default=0, help="use only the first N images (0 = all)")
    args = parser.parse_args()

    cfg = load_config(args.config)
    detector = make_detector(cfg)
    models = args.models or list(cfg["models"])

    # Load images once up front so disk reading isn't counted as model cost.
    paths = sorted(p for p in Path(args.source).expanduser().iterdir() if p.suffix.lower() in IMAGE_EXTS)
    paths = paths[:args.limit] if args.limit else paths
    images = [cv2.imread(str(p)) for p in paths]
    print(f"{len(images)} images from {args.source}, {args.reps} reps each, backend={cfg['backend']}\n")

    costs = {}
    print(f"{'model':<6} {'median ms':>10} {'mean ms':>9} {'min':>7} {'max':>7} {'~FPS':>6}")
    for name in models:
        detector.warmup(name)  # first run includes one-off setup; keep it out of the numbers
        # The Mac GPU also sets itself up again for each new image size, so warm up on real images too;
        # otherwise small samples (e.g. --limit 5) report several times the true cost.
        for img in images[:min(len(images), 10)]:
            detector.detect(img, name)
        times = [detector.detect(img, name).ms for _ in range(args.reps) for img in images]
        med = statistics.median(times)
        costs[name] = round(med, 1)
        print(f"{name:<6} {med:>10.1f} {statistics.mean(times):>9.1f} {min(times):>7.1f} "
              f"{max(times):>7.1f} {1000 / med:>6.1f}")

    print("\nPaste into the config's costs_ms:")
    print("costs_ms: {" + ", ".join(f"{k}: {v}" for k, v in costs.items()) + "}")


if __name__ == "__main__":
    main()
