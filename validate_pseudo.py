"""Is scoring against a big model (pseudo-labels) a usable stand-in for real labels?

On a labelled set, score the fixed models and a sweep of router policies twice: against the real
labels, and against the reference model's confident boxes. If both rank things the same way,
pseudo-labels can be used to tune and check the router where no labels exist (video, the
professor's images).

Usage (with the venv active):
    python validate_pseudo.py --eval runs/eval/coco_2000_seed3_holdout.pkl --ref x --ref-conf 0.5
"""

import argparse
import pickle
from pathlib import Path

import numpy as np

from yolo_router import load_config
from yolo_router.evaluate import match, pseudo_labels
from yolo_router.router import SCORES, features


def ranks(v):
    order = np.argsort(v)
    r = np.empty(len(v)); r[order] = np.arange(len(v))
    return r


def spearman(a, b):
    return float(np.corrcoef(ranks(np.array(a)), ranks(np.array(b)))[0, 1])


def main():
    parser = argparse.ArgumentParser(description="Check pseudo-label scoring against real labels.")
    parser.add_argument("--config", default="mac")
    parser.add_argument("--eval", required=True)
    parser.add_argument("--ref", default="x")
    parser.add_argument("--ref-conf", type=float, default=0.5)
    args = parser.parse_args()

    from ultralytics.utils.metrics import ap_per_class
    cfg = load_config(args.config)
    rc, costs = cfg["router"], cfg["costs_ms"]
    real = pickle.loads(Path(args.eval).read_bytes())
    fake = pseudo_labels(real, args.ref, args.ref_conf)
    files = real["files"]
    models = [m for m in ["n", "s", "m", "l"] if m != args.ref]

    def scorer(cache):
        parts = {m: [(match(cache["dets"][m][f].xyxy, cache["dets"][m][f].cls, cache["dets"][m][f].conf,
                            *cache["gt"][f]), cache["dets"][m][f].conf, cache["dets"][m][f].cls) for f in files]
                 for m in models}
        tcls = np.concatenate([cache["gt"][f][1] for f in files])

        def score_picks(picks):
            ch = [parts[p][i] for i, p in enumerate(picks)]
            return float(ap_per_class(np.concatenate([c[0] for c in ch]), np.concatenate([c[1] for c in ch]),
                                      np.concatenate([c[2] for c in ch]), tcls)[5].mean())
        return score_picks

    s_real, s_fake = scorer(real), scorer(fake)
    feats = [features(real["dets"][rc["first"]][f], rc) for f in files]
    mid_low = np.array([SCORES["mid_low"](x) for x in feats])

    rows = [(f"always-{m}", np.array([m] * len(files), dtype=object)) for m in models]
    for thr in [1, 2, 3, 4, 5, 5.5, 6, 7, 8, 10, 12, 15]:
        for big in ["m", "l"]:
            p = np.array([rc["first"]] * len(files), dtype=object)
            p[mid_low >= thr] = big
            rows.append((f"s, mid_low >= {thr} -> {big}", p))

    print(f"{Path(args.eval).name}: real labels vs pseudo-labels ({args.ref} conf >= {args.ref_conf})\n")
    print(f"{'policy':<26} {'cost ms':>8} {'real mAP':>9} {'pseudo mAP':>11}")
    real_v, fake_v = [], []
    for name, p in rows:
        r, f = s_real(p), s_fake(p)
        cost = np.mean([costs[x] if x == rc["first"] or name.startswith("always") else costs[rc["first"]] + costs[x] for x in p])
        real_v.append(r); fake_v.append(f)
        if name.startswith("always") or "5.5" in name or name.endswith("10 -> l") or name.endswith("2 -> l"):
            print(f"{name:<26} {cost:>8.1f} {r:>9.3f} {f:>11.3f}")
    print(f"\nRank agreement across {len(rows)} policies (Spearman, 1 = same order): {spearman(real_v, fake_v):.3f}")
    print(f"Linear correlation: {np.corrcoef(real_v, fake_v)[0, 1]:.3f}")


if __name__ == "__main__":
    main()
