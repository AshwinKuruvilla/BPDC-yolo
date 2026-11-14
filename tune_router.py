"""Tune the photo router offline from cached detections (see evaluate_models.py).

For every candidate uncertainty score, threshold and escalation target, simulate the router on the
tuning set: per image, keep nano's detections or swap in the bigger model's, and charge
cost(n) + cost(escalated model). Keep the cheapest policy that reaches the accuracy target
(reference model's mAP50-95 minus max_map_drop), then check it once on the separate test set.

Usage (with the venv active):
    python tune_router.py --tune runs/eval/coco_500_seed0.pkl --test runs/eval/coco_500_seed1_test.pkl
    python tune_router.py --tune A.pkl B.pkl C.pkl --margin 0.005     # several caches merged
"""

import argparse
import itertools
import pickle
from pathlib import Path

import numpy as np

from yolo_router import load_config
from yolo_router.evaluate import match, pseudo_labels
from yolo_router.router import SCORES, features

MODELS = ["n", "s", "m", "l", "x"]
QUANTILES = np.arange(0, 101, 5)


class Sim:
    """Precomputes per-image matches for every model so each policy's mAP takes milliseconds."""

    def __init__(self, cache_paths, rcfg, pseudo=None):
        # one or more caches, merged (they must not share images)
        paths = [cache_paths] if isinstance(cache_paths, (str, Path)) else cache_paths
        self.files, gt, dets = [], {}, {m: {} for m in MODELS}
        for p in paths:
            c = pickle.loads(Path(p).read_bytes())
            if pseudo:
                c = pseudo_labels(c, pseudo[0], pseudo[1])
            assert not set(c["files"]) & set(self.files), f"{p} shares images with another tuning cache"
            self.files += c["files"]
            gt.update(c["gt"])
            for m in MODELS:
                dets[m].update(c["dets"][m])
        self.parts = {m: [(match(dets[m][f].xyxy, dets[m][f].cls, dets[m][f].conf, *gt[f]),
                           dets[m][f].conf, dets[m][f].cls) for f in self.files] for m in MODELS}
        self.target_cls = np.concatenate([gt[f][1] for f in self.files])
        self.feats = [features(dets[rcfg["first"]][f], rcfg) for f in self.files]

    def map(self, picks):
        """picks: model name per image. Returns mAP50-95 of that combination."""
        from ultralytics.utils.metrics import ap_per_class
        chosen = [self.parts[m][i] for i, m in enumerate(picks)]
        out = ap_per_class(np.concatenate([c[0] for c in chosen]), np.concatenate([c[1] for c in chosen]),
                           np.concatenate([c[2] for c in chosen]), self.target_cls)
        return float(out[5].mean())


def apply(scores, levels, first="n"):
    """levels: [(threshold, model), ...] low to high. Same rule as router.choose_model."""
    picks = np.array([first] * len(scores), dtype=object)
    for thr, model in levels:
        picks[scores >= thr] = model
    return picks


def cost_of(picks, costs, first="n"):
    return float(np.mean([costs[first] + (costs[p] if p != first else 0) for p in picks]))


def main():
    parser = argparse.ArgumentParser(description="Tune the photo router from cached detections.")
    parser.add_argument("--config", default="mac")
    parser.add_argument("--tune", required=True, nargs="+", help="cache .pkl file(s) to tune on (merged)")
    parser.add_argument("--test", help="separate cache .pkl to check the chosen policy on")
    parser.add_argument("--first", help="override the config's first model (e.g. s)")
    parser.add_argument("--margin", type=float, default=0.0,
                        help="require tuning-set mAP >= target + margin (guards against overfitting a fine search)")
    parser.add_argument("--coarse", action="store_true", help="old search: 5%% steps (single), 10%% steps (two-level)")
    parser.add_argument("--pseudo", help="tune against a model instead of human labels, as MODEL:CONF (e.g. x:0.5)")
    parser.add_argument("--plot", default="runs/router/pareto_tune.png", help="where to save the accuracy-vs-cost plot")
    args = parser.parse_args()

    cfg = load_config(args.config)
    rcfg, costs, prof = cfg["router"], cfg["costs_ms"], cfg["profiles"]["photo"]
    if args.first:
        rcfg["first"] = args.first
    first = rcfg["first"]
    bigger = MODELS[MODELS.index(first) + 1:]
    if args.pseudo:
        # never escalate to the model that supplies the pseudo-labels: it always "agrees with itself"
        bigger = [m for m in bigger if m != args.pseudo.split(":")[0]]
    pseudo = (args.pseudo.split(":")[0], float(args.pseudo.split(":")[1])) if args.pseudo else None
    if pseudo:
        print(f"PSEUDO-LABELS: tuning against {pseudo[0]}'s boxes with conf >= {pseudo[1]}")
    tune = Sim(args.tune, rcfg, pseudo)

    base = {m: tune.map([m] * len(tune.files)) for m in MODELS}
    target = base[prof["reference_model"]] - prof["max_map_drop"]
    print("Baselines on tuning set (mAP50-95 @ ms):",
          ", ".join(f"{m} {base[m]:.3f} @ {costs[m]}" for m in MODELS))
    print(f"Target: {prof['reference_model']} {base[prof['reference_model']]:.3f} - {prof['max_map_drop']} = {target:.3f}\n")

    results = []  # (cost, map, score_name, levels)
    for name, fn in SCORES.items():
        scores = np.array([fn(f) for f in tune.feats], dtype=float)
        thr = sorted({float(round(v, 3)) for v in np.percentile(scores, QUANTILES)})
        if args.coarse:
            single, pairs = thr, thr[::2]
        else:
            uniq = np.unique(scores.round(3))
            # every distinct score value (capped at ~200 by 0.5% percentiles); two-level pairs at 5% steps
            single = uniq.tolist() if len(uniq) <= 200 else sorted({float(round(v, 3)) for v in np.percentile(scores, np.arange(0, 100.01, 0.5))})
            pairs = thr
        for t, m in itertools.product(single, bigger):                       # one escalation level
            p = apply(scores, [(t, m)], first)
            results.append((cost_of(p, costs, first), tune.map(p), name, [(t, m)]))
        for (t1, t2), (m1, m2) in itertools.product(itertools.combinations(pairs, 2),
                                                    itertools.combinations(bigger, 2)):
            p = apply(scores, [(t1, m1), (t2, m2)], first)                     # two levels
            results.append((cost_of(p, costs, first), tune.map(p), name, [(t1, m1), (t2, m2)]))

    ok = [r for r in results if r[1] >= target + args.margin]
    print(f"{len(results)} policies simulated; {len(ok)} reach the target"
          f"{f' + margin {args.margin}' if args.margin else ''}.\n")
    print("Cheapest policy per score that reaches the target:")
    best_per = {}
    for r in sorted(ok):
        best_per.setdefault(r[2], r)
    for name, r in best_per.items():
        print(f"  {name:<12} mAP {r[1]:.3f}  cost {r[0]:5.1f} ms  levels {r[3]}")
    ref_cost = costs[prof["reference_model"]]
    cheap = [r for r in results if r[0] <= ref_cost]
    if cheap:
        r = max(cheap, key=lambda r: r[1])
        print(f"\nBest accuracy at or below always-{prof['reference_model']}'s cost ({ref_cost} ms): "
              f"mAP {r[1]:.3f} at {r[0]:.1f} ms, score={r[2]}, levels={r[3]}")
    if not ok:
        return
    best = min(ok)
    saving = 1 - best[0] / costs[prof["reference_model"]]
    print(f"\nChosen (first={first}): score={best[2]}, levels={best[3]}: mAP {best[1]:.3f} at {best[0]:.1f} ms "
          f"({saving:.0%} cheaper than always-{prof['reference_model']})")

    if args.test:
        test = Sim(args.test, rcfg, pseudo)
        tbase = {m: test.map([m] * len(test.files)) for m in MODELS}
        scores = np.array([SCORES[best[2]](f) for f in test.feats], dtype=float)
        p = apply(scores, best[3], first)
        tmap, tcost = test.map(p), cost_of(p, costs, first)
        ttarget = tbase[prof["reference_model"]] - prof["max_map_drop"]
        esc = {m: int((p == m).sum()) for m in MODELS}
        print(f"\nTEST SET (unseen while tuning): router mAP {tmap:.3f} at {tcost:.1f} ms | "
              f"target {ttarget:.3f} | always-{prof['reference_model']} {tbase[prof['reference_model']]:.3f} "
              f"@ {costs[prof['reference_model']]} ms | picks {esc}")
        print("  test baselines:", ", ".join(f"{m} {tbase[m]:.3f}" for m in MODELS))

    # Save the accuracy-vs-cost picture: every policy, the baselines, the chosen one.
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plot_path = Path(args.plot); plot_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 5.5))
    ax.scatter([r[0] for r in results], [r[1] for r in results], s=5, alpha=0.25, color="#8aa4c0", label="simulated router policies")
    ax.plot([costs[m] for m in MODELS], [base[m] for m in MODELS], "o-", color="#1f4e79", label="always one model")
    for m in MODELS:
        ax.annotate(m, (costs[m], base[m]), textcoords="offset points", xytext=(6, -10))
    ax.axhline(target, ls="--", color="#c0504d", lw=1, label=f"target {target:.3f}")
    ax.scatter([best[0]], [best[1]], s=90, marker="*", color="#e8a33d", zorder=5, label="chosen policy")
    ax.set_xlabel(f"average ms per image ({args.config} costs)")
    ax.set_ylabel(f"mAP50-95 (tuning set, {len(tune.files)} images)")
    ax.legend(loc="lower right"); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(plot_path, dpi=130)
    print(f"\nPlot saved to {plot_path}")
    print("\nFor the config's router section:")
    print(f"  score: {best[2]}\n  levels:")
    for t, m in best[3]:
        print(f"    - {{threshold: {t}, model: {m}}}")


if __name__ == "__main__":
    main()
