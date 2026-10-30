"""Run a YOLO26 model on a video and report per-frame speed and detection counts.

Usage (with the venv active):
    python video.py --source videos/simple.mp4
    python video.py --source videos/cluttered.mp4 --model yolo26x.pt
    python video.py --source videos/cluttered.mp4 --conf 0.5
"""

import argparse

from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser(description="Time a YOLO26 model on a video.")
    parser.add_argument("--model", default="yolo26n.pt", help="e.g. yolo26n.pt, yolo26s.pt, yolo26m.pt, yolo26l.pt, yolo26x.pt")
    parser.add_argument("--source", required=True, help="path to a video file")
    parser.add_argument("--conf", type=float, default=0.25, help="minimum confidence to keep a box (0-1)")
    args = parser.parse_args()

    model = YOLO(args.model)

    # stream=True yields one frame's result at a time instead of holding the whole video in memory.
    # save=True writes an annotated copy of the video to runs/detect/predict-N.
    results = model.predict(args.source, device="mps", conf=args.conf, stream=True, save=True, verbose=False)

    times_ms, counts = [], []
    total_frames = 0
    for i, r in enumerate(results):
        total_frames += 1
        if i == 0:
            continue  # frame 0 includes one-off GPU warm-up, so leave it out of the stats
        times_ms.append(r.speed["inference"])
        counts.append(len(r.boxes))

    if not times_ms:
        print("Not enough frames to report stats (need at least 2).")
        return

    avg_ms = sum(times_ms) / len(times_ms)
    print(f"Model:                    {args.model}")
    print(f"Source:                   {args.source}")
    print(f"Frames processed:         {total_frames} ({len(times_ms)} in stats, frame 0 skipped)")
    print(f"Avg inference:            {avg_ms:.1f} ms/frame")
    print(f"Approx FPS:               {1000 / avg_ms:.1f}")
    print(f"Avg detections per frame: {sum(counts) / len(counts):.1f}")
    print(f"Annotated video saved to: {model.predictor.save_dir}")


if __name__ == "__main__":
    main()
