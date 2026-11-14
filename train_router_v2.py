"""Router v2: learn the uncertainty score instead of hand-picking it.

For every tuning image: describe the first model's output (features() in yolo_router/router.py) and
measure how much the bigger model actually improved it (correct boxes gained minus false ones, at
conf >= 0.25). Fit a ridge (regularised linear) model predicting that gain. Escalate when the
prediction is above a threshold.

Honesty: predictions used to choose the threshold are 5-fold out-of-fold (each image predicted by a
model that never saw it). The final model is then fitted on all tuning images and saved as JSON.
Check it afterwards, once, on the holdout with final_check.py.

Usage (with the venv active):
    python train_router_v2.py --tune runs/eval/coco_500_seed0.pkl runs/eval/coco_500_seed1_test.pkl \
        runs/eval/coco_2000_seed2_final.pkl --margin 0.005
"""

import argparse
import json
from pathlib import Path

import numpy as np

from tune_router import Sim, apply, cost_of
from yolo_router import load_config

FEATURES = ["n_sure", "n_mid", "n_low", "n_small", "n_cross", "max_conf", "h1", "h2", "h3", "h4", "h5",
            "h6", "h7", "h8", "h9", "sum_unsure", "mean_top5", "n_classes", "mean_area", "min_area"]


def quality(part):
    """Per-image quality of one model's boxes at conf >= 0.25: correct minus false (IoU-averaged)."""
    tp, conf, _ = part
    ok = tp[conf >= 0.25].mean(1) if len(conf) else np.zeros(0)
    return float(ok.sum() - (1 - ok).sum())


def fit_ridge(X, y, lam):
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Z = (X - mu) / sd
    A = Z.T @ Z + lam * np.eye(Z.shape[1])
    coef = np.linalg.solve(A, Z.T @ (y - y.mean()))
    return mu, sd, coef, float(y.mean())


def predict(model, X):
    mu, sd, coef, b = model
    return ((X - mu) / sd) @ coef + b


def main():
    parser = argparse.ArgumentParser(description="Train the learned router score (v2).")
    parser.add_argument("--config", default="mac")
    parser.add_argument("--tune", nargs="+", required=True)
    parser.add_argument("--margin", type=float, default=0.005)
    parser.add_argument("--lam", type=float, default=10.0, help="ridge regularisation strength")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--target", choices=["gain", "helps"], default="gain",
                        help="gain: predict boxes gained; helps: predict whether the bigger model helps at all (0/1)")
    parser.add_argument("--out", default=None, help="where to save the model (default configs/learned_score_<config>.json)")
    args = parser.parse_args()

    cfg = load_config(args.config)
    rc, costs, prof = cfg["router"], cfg["costs_ms"], cfg["profiles"]["photo"]
    first = rc["first"]
    sim = Sim(args.tune, rc)
    n = len(sim.files)
    X = np.array([[f[k] for k in FEATURES] for f in sim.feats], dtype=float)
    base = {m: sim.map([m] * n) for m in ["s", "m", "l"]}
    target = base[prof["reference_model"]] - prof["max_map_drop"] + args.margin
    print(f"{n} tuning images; target mAP {target:.3f} (always-{prof['reference_model']} "
          f"{base[prof['reference_model']]:.3f} - {prof['max_map_drop']} + margin {args.margin})\n")

    results = []
    for big in ["m", "l"]:
        y = np.array([quality(sim.parts[big][i]) - quality(sim.parts[first][i]) for i in range(n)])
        if args.target == "helps":
            y = (y > 0).astype(float)
        # out-of-fold predictions
        rng = np.random.default_rng(0)
        fold = rng.permutation(n) % args.folds
        oof = np.zeros(n)
        for k in range(args.folds):
            m = fit_ridge(X[fold != k], y[fold != k], args.lam)
            oof[fold == k] = predict(m, X[fold == k])
        corr = np.corrcoef(oof, y)[0, 1]
        print(f"escalate to {big}: mean gain {y.mean():+.2f} boxes/image; out-of-fold prediction vs actual "
              f"correlation {corr:.3f}")
        for t in sorted(set(np.percentile(oof, np.arange(0, 100.01, 0.5)).round(4))):
            picks = apply(oof, [(t, big)], first)
            results.append((cost_of(picks, costs, first), sim.map(picks), big, float(t), corr))

    ok = [r for r in results if r[1] >= target]
    best = min(ok) if ok else None
    # v1 for comparison, same images and target
    v1_scores = np.array([f["n_mid"] + 0.5 * f["n_low"] for f in sim.feats])
    v1 = []
    for t in sorted(set(v1_scores)):
        p = apply(v1_scores, [(t, "l")], first)
        v1.append((cost_of(p, costs, first), sim.map(p), t))
    v1_best = min(r for r in v1 if r[1] >= target)
    print(f"\nCheapest setting reaching the target on the tuning images:")
    print(f"  v1 (mid_low >= {v1_best[2]} -> l):              mAP {v1_best[1]:.3f} at {v1_best[0]:.1f} ms")
    if best:
        print(f"  v2 (learned >= {best[3]:.3f} -> {best[2]}, out-of-fold): mAP {best[1]:.3f} at {best[0]:.1f} ms")
    else:
        print("  v2: no setting reached the target")
        return

    # final model on all tuning images, for the chosen escalation model
    y = np.array([quality(sim.parts[best[2]][i]) - quality(sim.parts[first][i]) for i in range(n)])
    if args.target == "helps":
        y = (y > 0).astype(float)
    mu, sd, coef, b = fit_ridge(X, y, args.lam)
    out = Path(args.out or f"configs/learned_score_{args.config}.json")
    out.write_text(json.dumps({"features": FEATURES, "mean": mu.tolist(), "std": sd.tolist(), "coef": coef.tolist(),
                               "intercept": b, "first": first, "big": best[2], "threshold": best[3],
                               "trained_on": [Path(p).name for p in args.tune], "lam": args.lam, "target": args.target}, indent=1))
    top = sorted(zip(FEATURES, coef), key=lambda kv: -abs(kv[1]))[:6]
    print(f"\nSaved {out}. Strongest features (standardised weights): "
          + ", ".join(f"{k} {v:+.2f}" for k, v in top))
    print(f"For the config: score: learned, learned_path: {out}, levels: [{{threshold: {best[3]:.3f}, model: {best[2]}}}]")


if __name__ == "__main__":
    main()
