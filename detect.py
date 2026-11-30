"""Run a YOLO26 model on images, print every detection, and open the annotated results.

Usage (with the venv active):
    python detect.py                                   # yolo26m on trialpers/
    python detect.py --model yolo26n.pt                # choose a model size (or just: --model n)
    python detect.py --source trialpers/desk_laptop_phone_clutter.jpg
    python detect.py --conf 0.5                        # only show confident detections
    python detect.py --no-open                         # don't open Preview
"""

import argparse
import subprocess
import sys
from pathlib import Path

from ultralytics import YOLO

from yolo_router.backends import best_device


def main():
    parser = argparse.ArgumentParser(description="Run YOLO26 and view the boxes.")
    parser.add_argument("--model", default="yolo26m.pt", help="yolo26n.pt ... yolo26x.pt, or just n / s / m / l / x")
    parser.add_argument("--source", default="trialpers/", help="an image, or a folder of images")
    parser.add_argument("--conf", type=float, default=0.25, help="minimum confidence to keep a box (0-1)")
    parser.add_argument("--no-open", action="store_true", help="don't open the annotated images in Preview")
    args = parser.parse_args()

    # accept short names (n, s, m, l, x) like video.py does
    short = {k: f"yolo26{k}.pt" for k in "nsmlx"}
    model = YOLO(short.get(args.model, args.model))

    # save=True draws the boxes + confidences onto copies of the images in runs/detect/predict-N.
    results = model.predict(args.source, device=best_device(), conf=args.conf, save=True, verbose=False)

    print(f"\nModel: {args.model}   source: {args.source}   conf >= {args.conf}")
    for r in results:
        name = Path(r.path).name
        print(f"\n== {name}  ({len(r.boxes)} detections, {r.speed['inference']:.0f} ms)")
        # Highest confidence first. Box = pixel corners (x1, y1) top-left to (x2, y2) bottom-right.
        for b in sorted(r.boxes, key=lambda b: -float(b.conf)):
            x1, y1, x2, y2 = (int(v) for v in b.xyxy[0])
            print(f"  {r.names[int(b.cls)]:<14} {float(b.conf):.2f}   box=({x1},{y1})-({x2},{y2})")

    if not results:
        print("No images found.")
        return

    save_dir = Path(results[0].save_dir)
    print(f"\nAnnotated images saved to: {save_dir}")

    if not args.no_open and sys.platform == "darwin":
        images = sorted(p for p in save_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"})
        # Opens them all in one Preview window; use the arrow keys to flip through.
        subprocess.run(["open", "-a", "Preview", *map(str, images)])


if __name__ == "__main__":
    main()
