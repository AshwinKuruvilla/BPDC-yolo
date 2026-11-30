"""Download ~1,024 COCO *training* photos for Hailo calibration (about 160 MB). Never use val/test images here:
they would leak into our accuracy checks. Replace with real footage frames when the application is known.

    python deploy/fetch_calibration.py          # -> runs/pi_kit/calib/ and calib.yaml
"""
import argparse
import random
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

URL = "http://images.cocodataset.org/train2017/{:012d}.jpg"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1024)
    ap.add_argument("--out", default="runs/pi_kit/calib")
    a = ap.parse_args()
    img = Path(a.out) / "images" / "val"           # Ultralytics' exporter reads the "val" split
    img.mkdir(parents=True, exist_ok=True)
    have = len(list(img.glob("*.jpg")))

    def get(i):
        p = img / f"{i:012d}.jpg"
        if p.exists():
            return 0
        try:
            data = urllib.request.urlopen(URL.format(i), timeout=20).read()
        except (urllib.error.URLError, TimeoutError, OSError):
            return 0                                # most ids don't exist in the training set
        p.write_bytes(data)
        return 1

    ids = random.Random(11).sample(range(1, 581930), 12000)
    with ThreadPoolExecutor(8) as ex:
        for k in range(0, len(ids), 64):
            if have >= a.n:
                break
            have += sum(ex.map(get, ids[k:k + 64]))
    files = sorted(img.glob("*.jpg"))
    for extra in files[a.n:]:
        extra.unlink()
    names = "\n".join(f"  {i}: class{i}" for i in range(80))
    (Path(a.out) / "calib.yaml").write_text(f"train: images/val\nval: images/val\nnames:\n{names}\n")
    print(f"{min(len(files), a.n)} calibration images in {img}")


if __name__ == "__main__":
    main()
