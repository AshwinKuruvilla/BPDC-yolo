"""Run every model on every frame of a video and cache the detections (and real ms), like
evaluate_models.py does for COCO. Video has no human labels, so caches are scored with pseudo-labels
(the big model's confident boxes); see validate_pseudo.py for why that's reasonable.

Usage (with the venv active):
    python cache_video.py --source videos/cluttered.mp4
    python cache_video.py --source "videos/lab_trial.MOV" --stride 2
"""

import argparse
import pickle
from pathlib import Path

import cv2

from yolo_router import load_config, make_detector


def main():
    parser = argparse.ArgumentParser(description="Cache every model's detections for a video.")
    parser.add_argument("--source", required=True)
    parser.add_argument("--config", default="mac")
    parser.add_argument("--models", nargs="*", help="default: all in config")
    parser.add_argument("--stride", type=int, default=1, help="use every Nth frame")
    args = parser.parse_args()

    cfg = load_config(args.config)
    det = make_detector(cfg)
    models = args.models or list(cfg["models"])
    stem = Path(args.source).stem.replace(" ", "_")
    cap = cv2.VideoCapture(args.source)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    frames, i = [], 0
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        if i % args.stride == 0:
            frames.append(fr)
        i += 1
    cap.release()
    keys = [f"{stem}:{k * args.stride:05d}" for k in range(len(frames))]
    print(f"{args.source}: {len(frames)} frames ({fps:.0f} fps source, stride {args.stride}), {frames[0].shape[1]}x{frames[0].shape[0]}")

    out = Path("runs/eval") / f"video_{stem}.pkl"
    out.parent.mkdir(parents=True, exist_ok=True)
    cache = {"files": keys, "gt": {k: None for k in keys}, "dets": {}, "fps": fps, "source": args.source}
    for m in models:
        det.warmup(m)
        cache["dets"][m] = {k: det.detect(fr, m, conf=0.001) for k, fr in zip(keys, frames)}
        ms = sorted(d.ms for d in cache["dets"][m].values())
        print(f"  {m}: median {ms[len(ms) // 2]:.1f} ms/frame")
        out.write_bytes(pickle.dumps(cache))
    print(f"cached in {out}")


if __name__ == "__main__":
    main()
