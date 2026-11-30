"""First thing to run on the Pi. Checks one thing at a time and stops at the first failure.

    python deploy/preflight.py [--models s l] [--config pi]
"""
import argparse
import json
import platform
import statistics as st
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from deploy.build_pi_kit import square  # noqa: E402


def compare(det, m, ref, folder):
    from yolo_router.evaluate import box_iou
    total = found = 0
    dconf = []
    for f, r in ref.items():
        a = np.array([x for x in r[m] if x[4] >= 0.5], dtype=float).reshape(-1, 6)
        d = det.detect(square(cv2.imread(str(folder / f))), m, conf=0.05)
        total += len(a)
        if len(a) and len(d):
            iou = box_iou(a[:, :4], d.xyxy) * (a[:, 5][:, None] == d.cls[None])
            j, ok = iou.argmax(1), iou.max(1) >= 0.7
            found += int(ok.sum())
            dconf += list(d.conf[j[ok]] - a[ok, 4])
    return found / max(total, 1), float(np.mean(dconf)) if dconf else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="pi")
    ap.add_argument("--models", nargs="*", default=["s", "l"])
    a = ap.parse_args()
    from yolo_router import load_config, make_detector
    cfg = load_config(a.config)
    print(f"1. Machine: {platform.machine()}, Python {platform.python_version()}")
    if cfg["backend"] == "hailo":
        import hailo_platform
        print("2. Hailo library:", getattr(hailo_platform, "__version__", "found"))
    for m in a.models:
        assert Path(cfg["models"][m]).exists(), f"missing {cfg['models'][m]}"
    print("3. Model files present:", a.models)
    ref_dir = ROOT / "runs/pi_kit/reference"
    ref = json.loads((ref_dir / "reference.json").read_text()) if (ref_dir / "reference.json").exists() else None
    blank = np.zeros((720, 1280, 3), np.uint8)
    for i, m in enumerate(a.models):                # alone first: a fresh connection and a single model
        det = make_detector(cfg)
        det.warmup(m)
        t = st.median(det.detect(blank, m).ms for _ in range(30))
        print(f"4. {m} {'alone' if i == 0 else 'after earlier models loaded'}: {t:.1f} ms per frame, whole call")
        if ref:
            share, dc = compare(det, m, ref, ref_dir / "images")
            print(f"   finds {share:.0%} of the Mac's confident boxes; confidence change {dc:+.3f}"
                  + ("   <-- CHECK THE CONVERSION" if share < 0.85 else ""))
    det = make_detector(cfg)
    for m in a.models:
        det.warmup(m)
    print("5. All loaded together: OK")
    if len(a.models) > 1:
        x, y = a.models[:2]
        same = st.median(det.detect(blank, x).ms for _ in range(30))
        mixed = []
        for _ in range(30):
            det.detect(blank, y)
            mixed.append(det.detect(blank, x).ms)
        print(f"6. Switching: {x} takes {same:.1f} ms in a row, {st.median(mixed):.1f} ms right after {y}")
    print("PREFLIGHT PASSED. Next: python deploy/worth_it.py")


if __name__ == "__main__":
    main()
