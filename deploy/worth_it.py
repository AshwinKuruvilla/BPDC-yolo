"""Is the router worth using on this machine? Times each way of working on the same frames, including switching.

Speed only. The accuracy columns are the Mac's COCO-holdout numbers, so treat the verdict as provisional until
accuracy is re-measured with the compiled models.

    python deploy/worth_it.py [--config pi] [--images DIR]
"""
import argparse
import sys
import time
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
MAP = {"s": 0.4715, "m": 0.5174, "l": 0.535, "router": 0.5070}   # Mac, COCO holdout
MIX_M = 0.78                                                        # random s/m mix with the router's accuracy


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="pi")
    ap.add_argument("--images", default=str(ROOT / "runs/pi_kit/reference/images"))
    a = ap.parse_args()
    from yolo_router import load_config, make_detector
    from yolo_router.router import Router
    cfg = load_config(a.config)
    det = make_detector(cfg)
    router = Router(cfg, det)
    imgs = [cv2.imread(str(p)) for p in sorted(Path(a.images).glob("*.jp*g"))]
    assert imgs, f"no images in {a.images}"
    have = [m for m in "sml" if Path(cfg["models"][m]).exists()]
    for m in have:
        det.warmup(m)
    for im in imgs[:10]:
        for m in have:
            det.detect(im, m)
    ways = {f"always-{m}": (lambda m=m: [det.detect(i, m) for i in imgs]) for m in have}
    ways["router"] = lambda: [router.route(i) for i in imgs]
    ways["router, batched"] = lambda: router.route_batch(imgs)
    ms = {k: [] for k in ways}
    for r in range(3):                               # rotate the order so nobody always goes first
        ks = list(ways)
        for k in ks[r:] + ks[:r]:
            t = time.perf_counter()
            ways[k]()
            ms[k].append((time.perf_counter() - t) * 1000 / len(imgs))
    ms = {k: sorted(v)[1] for k, v in ms.items()}
    esc = sum(e["escalated_to"] is not None for e in router.log) / len(router.log)
    budget = 1000 / cfg["profiles"]["video"]["target_fps"]
    print(f"{len(imgs)} images, router escalated {esc:.0%}; budget {budget:.1f} ms ({1000 / budget:.0f} FPS)\n")
    for k, v in ms.items():
        print(f"{k:<16} {v:7.1f} ms   mAP (Mac) {MAP[k.split('-')[-1] if '-' in k else 'router']:.3f}   "
              f"{'fits' if v <= budget else 'too slow for'} {1000 / budget:.0f} FPS")
    if "m" in have and "s" in have:
        mix = (1 - MIX_M) * ms["always-s"] + MIX_M * ms["always-m"]
        best = min(ms["router"], ms["router, batched"])
        print(f"\nRandom s/m mix with the router's accuracy: {mix:.1f} ms (no switching cost included)")
        print("VERDICT (provisional):", "router is cheaper than a random mix" if best < mix else
              "router is NOT worth it here: a fixed model or a random mix is as cheap")
    if "l" in have and ms["always-l"] <= budget:
        print("l alone already fits the frame budget: for video, simply run l on every frame.")


if __name__ == "__main__":
    main()
