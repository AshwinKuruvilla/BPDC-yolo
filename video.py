"""Run a YOLO26 model on a video and report real per-frame speed and detection counts.

Uses the yolo_router detect() interface, so timing is honest wall-clock (it waits for the GPU to
finish; Ultralytics' own r.speed["inference"] under-reports on Apple's MPS), and the same script
will run on the Raspberry Pi with the Hailo backend.

Usage (with the venv active):
    python video.py --source videos/simple.mp4
    python video.py --source videos/cluttered.mp4 --model yolo26x.pt
    python video.py --source videos/cluttered.mp4 --conf 0.5 --no-save
    python video.py --source videos/cluttered.mp4 --router      # the video router (configs/mac.yaml video_router)
"""

import argparse
import statistics
import time
from pathlib import Path

import cv2

from yolo_router import load_config, make_detector
from yolo_router.sources import open_source
from yolo_router.video_router import VideoRouter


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
    parser.add_argument("--source", required=True, help="video file, or a USB camera number (0), or picam for the Pi camera")
    parser.add_argument("--conf", type=float, default=0.25, help="minimum confidence to keep a box (0-1)")
    parser.add_argument("--config", default="mac", help="config in configs/ (mac, pi)")
    parser.add_argument("--no-save", action="store_true", help="don't write the annotated video")
    parser.add_argument("--max-frames", type=int, default=0, help="stop after N frames (0 = until the video ends)")
    parser.add_argument("--router", action="store_true", help="use the video router instead of one model")
    args = parser.parse_args()

    cfg = load_config(args.config)
    detector = make_detector(cfg)
    router = None
    if args.router:
        router = VideoRouter(cfg, detector)
        router.warmup()
        model = f"router-{router.fast}+{router.big}"
    else:
        model = short_name(args.model, cfg)
        detector.warmup(model)  # load the model before the clock starts

    target = cfg["profiles"]["video"]["target_fps"]
    budget = 1000 / target
    try:
        cap = open_source(args.source, target)
    except (OSError, ImportError) as e:
        raise SystemExit(str(e))
    live = args.source == "picam" or args.source.isdigit()
    if live and not args.max_frames:
        args.max_frames = int(target * 20)   # a camera never ends: default to about 20 seconds
    fps_in = cap.get(cv2.CAP_PROP_FPS) or 30
    out_path, writer = None, None
    if not args.no_save:
        out_path = Path("runs/video") / f"{'camera' if args.source.isdigit() else Path(args.source).stem}_{model}.mp4"
        out_path.parent.mkdir(parents=True, exist_ok=True)

    det_ms, frame_ms, counts = [], [], []
    i = 0
    while not args.max_frames or i < args.max_frames:
        start = time.perf_counter()
        ok, frame = cap.read()
        if not ok:
            break
        if router:
            t0 = time.perf_counter()
            dets = router.step(frame, out_conf=args.conf)
            dets.ms = (time.perf_counter() - t0) * 1000   # whole router step: fast model (+ big model if run)
        else:
            dets = detector.detect(frame, model, conf=args.conf)
        if out_path:
            if writer is None:
                h, w = frame.shape[:2]
                writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps_in, (w, h))
            draw(frame, dets)
            if router:
                tag = "BIG MODEL" if dets.extra.get("ran_big") else "fast + tracking"
                cv2.putText(frame, f"{tag}  lag {dets.extra.get('lag_ms', 0):.0f} ms", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255) if dets.extra.get("ran_big") else (0, 160, 0), 2)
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
    label = model if router else f"{model} ({cfg['models'][model]})"
    print(f"Model:                    {label}, backend={cfg['backend']}")
    print(f"Source:                   {args.source}")
    print(f"Frames processed:         {i} ({len(det_ms)} in stats, frame 0 skipped)")
    print(f"Avg detect time:          {avg:.1f} ms/frame (median {statistics.median(det_ms):.1f})")
    print(f"Approx FPS (detect only): {1000 / avg:.1f}")
    print(f"Avg whole-loop time:      {statistics.mean(frame_ms):.1f} ms/frame "
          f"(~{1000 / statistics.mean(frame_ms):.1f} FPS incl. reading/drawing/saving)")
    print(f"Avg detections per frame: {sum(counts) / len(counts):.1f}")
    print(f"Real-time at {target} FPS?      {'yes' if avg <= budget else 'no'} (budget {budget:.1f} ms, on average)")
    if router:
        log = router.log[1:]
        lag, real_lag = 0.0, []
        for ms in det_ms:                                  # lag behind the stream, from real step times
            lag = max(0.0, lag + ms - budget)
            real_lag.append(lag)
        print(f"Big-model frames:         {sum(e['big'] for e in log)} of {len(log)} "
              f"({sum(e['big'] for e in log) / len(log):.0%})")
        print(f"Max lag behind stream:    {max(real_lag):.0f} ms (real step times)")
    if out_path:
        print(f"Annotated video saved to: {out_path}")


if __name__ == "__main__":
    main()
