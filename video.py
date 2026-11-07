"""Run a YOLO26 model on a video and report real per-frame speed and detection counts.

Uses the yolo_router detect() interface, so timing is honest wall-clock (it waits for the GPU to
finish; Ultralytics' own r.speed["inference"] under-reports on Apple's MPS), and the same script
will run on the Raspberry Pi with the Hailo backend.

Usage (with the venv active):
    python video.py --source videos/simple.mp4
    python video.py --source videos/cluttered.mp4 --model yolo26x.pt
    python video.py --source videos/cluttered.mp4 --conf 0.5 --no-save
"""

import argparse
import statistics
import time
from pathlib import Path

import cv2

from yolo_router import load_config, make_detector


def short_name(model, cfg):
    """Accept 'yolo26x.pt' or 'x'; return the config's short name ('x')."""
    for name, f in cfg["models"].items():
        if model in (name, f, Path(f).name):
            return name
    raise SystemExit(f"Unknown model {model!r}; options: {list(cfg['models'])}")


def draw(frame, dets):
    """Draw boxes and 'label conf' tags onto the frame (in place)."""
    for (x1, y1, x2, y2), c, k in zip(dets.xyxy.astype(int), dets.conf, dets.cls):
        colour = tuple(int(v) for v in ((k * 67) % 255, (k * 131) % 255, (k * 199) % 255))
        cv2.rectangle(frame, (x1, y1), (x2, y2), colour, 2)
        label = f"{dets.names[int(k)]} {c:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(frame, (x1, max(0, y1 - th - 6)), (x1 + tw + 4, y1), colour, -1)
        cv2.putText(frame, label, (x1 + 2, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)


def main():
    parser = argparse.ArgumentParser(description="Time a YOLO26 model on a video.")
    parser.add_argument("--model", default="yolo26n.pt", help="e.g. yolo26n.pt or just n (also s, m, l, x)")
    parser.add_argument("--source", required=True, help="path to a video file")
    parser.add_argument("--conf", type=float, default=0.25, help="minimum confidence to keep a box (0-1)")
    parser.add_argument("--config", default="mac", help="config in configs/ (mac, pi)")
    parser.add_argument("--no-save", action="store_true", help="don't write the annotated video")
    args = parser.parse_args()

    cfg = load_config(args.config)
    detector = make_detector(cfg)
    model = short_name(args.model, cfg)
    detector.warmup(model)  # load the model before the clock starts

    cap = cv2.VideoCapture(args.source)
    if not cap.isOpened():
        raise SystemExit(f"Could not open {args.source}")
    fps_in = cap.get(cv2.CAP_PROP_FPS) or 30
    out_path, writer = None, None
    if not args.no_save:
        out_path = Path("runs/video") / f"{Path(args.source).stem}_{model}.mp4"
        out_path.parent.mkdir(parents=True, exist_ok=True)

    det_ms, frame_ms, counts = [], [], []
    i = 0
    while True:
        start = time.perf_counter()
        ok, frame = cap.read()
        if not ok:
            break
        dets = detector.detect(frame, model, conf=args.conf)
        if out_path:
            if writer is None:
                h, w = frame.shape[:2]
                writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps_in, (w, h))
            draw(frame, dets)
            writer.write(frame)
        if i > 0:  # frame 0 is left out of the stats, as before
            det_ms.append(dets.ms)                                   # model time (pre/post-processing included)
            frame_ms.append((time.perf_counter() - start) * 1000)   # everything: read + detect + draw + write
            counts.append(len(dets))
        i += 1
    cap.release()
    if writer:
        writer.release()

    if not det_ms:
        print("Not enough frames to report stats (need at least 2).")
        return
    avg = statistics.mean(det_ms)
    print(f"Model:                    {model} ({cfg['models'][model]}), backend={cfg['backend']}")
    print(f"Source:                   {args.source}")
    print(f"Frames processed:         {i} ({len(det_ms)} in stats, frame 0 skipped)")
    print(f"Avg detect time:          {avg:.1f} ms/frame (median {statistics.median(det_ms):.1f})")
    print(f"Approx FPS (detect only): {1000 / avg:.1f}")
    print(f"Avg whole-loop time:      {statistics.mean(frame_ms):.1f} ms/frame "
          f"(~{1000 / statistics.mean(frame_ms):.1f} FPS incl. reading/drawing/saving)")
    print(f"Avg detections per frame: {sum(counts) / len(counts):.1f}")
    print(f"Real-time at 15 FPS?      {'yes' if avg <= 1000 / 15 else 'no'} (budget 66.7 ms)")
    if out_path:
        print(f"Annotated video saved to: {out_path}")


if __name__ == "__main__":
    main()
