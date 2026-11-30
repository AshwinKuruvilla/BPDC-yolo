"""Make runs/pi_kit/reference: 50 images plus the Mac's answers, to spot a broken conversion on the Pi.
Uses square padding, because Hailo models have a fixed square input (the Mac normally pads less).

    python deploy/build_pi_kit.py
"""
import json
import pickle
import shutil
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def square(im):
    h, w = im.shape[:2]
    s = max(h, w)
    t, l = (s - h) // 2, (s - w) // 2
    return cv2.copyMakeBorder(im, t, s - h - t, l, s - w - l, cv2.BORDER_CONSTANT, value=(114, 114, 114))


def main():
    from yolo_router import load_config, make_detector
    out = ROOT / "runs/pi_kit/reference"
    (out / "images").mkdir(parents=True, exist_ok=True)
    det = make_detector(load_config("mac"))
    c = pickle.loads((ROOT / "runs/eval/coco_500_seed0.pkl").read_bytes())   # tuning images, not the holdout
    ref = {}
    for f in c["files"][:50]:
        shutil.copy(Path("~/datasets/coco/val2017").expanduser() / f, out / "images" / f)
        im = square(cv2.imread(str(out / "images" / f)))
        ref[f] = {m: [[*map(float, b), float(k), int(n)] for b, k, n in zip(d.xyxy, d.conf, d.cls)]
                  for m in "nsml" for d in [det.detect(im, m, conf=0.05)]}
    (out / "reference.json").write_text(json.dumps(ref))
    print(f"{len(ref)} reference images in {out}")


if __name__ == "__main__":
    main()
