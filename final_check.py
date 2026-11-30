"""Score the router exactly as configured on a cached evaluation set, with a bootstrap error bar.

Use this once on a set that played no part in tuning, to get numbers you can report.

Usage (with the venv active):
    python final_check.py --eval runs/eval/coco_2000_seed2_final.pkl
    python final_check.py --eval runs/eval/coco_2000_seed2_final.pkl --also "mid_low:5.65:l"
"""

import argparse
import pickle
from pathlib import Path

import numpy as np

from yolo_router import load_config
from yolo_router.evaluate import match, pseudo_labels
from yolo_router.router import features, score

MODELS = ["n", "s", "m", "l", "x"]


def main():
    parser = argparse.ArgumentParser(description="Final, reportable check of the configured router.")
    parser.add_argument("--config", default="mac")
    parser.add_argument("--eval", required=True, help="cache .pkl not used for tuning")
    parser.add_argument("--also", nargs="*", default=[], help="extra policies to compare, as score:threshold:model")
    parser.add_argument("--boot", type=int, default=300, help="bootstrap resamples")
    parser.add_argument("--pseudo", help="score against a model instead of human labels, as MODEL:CONF (e.g. x:0.5)")
    args = parser.parse_args()

    from ultralytics.utils.metrics import ap_per_class
    cfg = load_config(args.config)
    rcfg, costs, prof = cfg["router"], cfg["costs_ms"], cfg["profiles"]["photo"]
    ref = prof["reference_model"]
    c = pickle.loads(Path(args.eval).read_bytes())
    if args.pseudo:
        ref_model, ref_conf = args.pseudo.split(":")
        c = pseudo_labels(c, ref_model, float(ref_conf))
        print(f"PSEUDO-LABELS: 'ground truth' = {ref_model}'s boxes with conf >= {ref_conf} (measures agreement with "
              f"{ref_model}, not truth; {ref_model} itself is left out)")
    files, gt, dets = c["files"], c["gt"], c["dets"]
    models = [m for m in MODELS if m in dets and not (args.pseudo and m == args.pseudo.split(":")[0])]
    parts = {m: [(match(dets[m][f].xyxy, dets[m][f].cls, dets[m][f].conf, *gt[f]), dets[m][f].conf, dets[m][f].cls)
                 for f in files] for m in models}
    tcls = [gt[f][1] for f in files]

    def map_of(picks, idx):
        ch = [parts[picks[i]][i] for i in idx]
        return float(ap_per_class(np.concatenate([x[0] for x in ch]), np.concatenate([x[1] for x in ch]),
                                  np.concatenate([x[2] for x in ch]), np.concatenate([tcls[i] for i in idx]))[5].mean())

    def policy_picks(score_name, levels, first):
        feats = [features(dets[first][f], rcfg) for f in files]
        sc = {**rcfg, "score": score_name}
        s = np.array([score(x, sc) for x in feats])
        picks = np.array([first] * len(files), dtype=object)
        for thr, m in levels:
            picks[s >= thr] = m
        return picks

    all_idx = np.arange(len(files))
    print(f"{Path(args.eval).name}: {len(files)} images, {sum(len(x) for x in tcls)} labelled objects")
    base = {m: map_of(np.array([m] * len(files), dtype=object), all_idx) for m in models}
    print("Baselines (mAP50-95 @ ms):", ", ".join(f"{m} {base[m]:.3f} @ {costs[m]}" for m in models))
    target = base[ref] - prof["max_map_drop"]
    print(f"Target: always-{ref} {base[ref]:.3f} - {prof['max_map_drop']} = {target:.3f}\n")

    policies = {f"CONFIGURED: {rcfg['score']}, levels {[(l['threshold'], l['model']) for l in rcfg['levels']]}":
                policy_picks(rcfg["score"], [(l["threshold"], l["model"]) for l in rcfg["levels"]], rcfg["first"])}
    for spec in args.also:
        name, thr, m = spec.split(":")
        policies[f"also: {name} >= {thr} -> {m}"] = policy_picks(name, [(float(thr), m)], rcfg["first"])

    rng = np.random.default_rng(0)
    boots = [rng.integers(0, len(files), len(files)) for _ in range(args.boot)]
    ref_picks = np.array([ref] * len(files), dtype=object)
    ref_boot = [map_of(ref_picks, b) for b in boots]
    for label, picks in policies.items():
        mp = map_of(picks, all_idx)
        cost = float(np.mean([costs[rcfg["first"]] + (costs[p] if p != rcfg["first"] else 0) for p in picks]))
        diff = np.array([map_of(picks, b) for b in boots]) - np.array(ref_boot)
        esc = int((picks != rcfg["first"]).sum())
        print(label)
        print(f"  mAP50-95 {mp:.3f} ({'meets' if mp >= target else 'MISSES'} target {target:.3f})  |  "
              f"cost {cost:.1f} ms vs always-{ref} {costs[ref]} ms ({1 - cost / costs[ref]:.0%} cheaper)  |  "
              f"escalated {esc}/{len(files)} ({esc / len(files):.0%})")
        print(f"  router - always-{ref}: {mp - base[ref]:+.4f}, bootstrap 95% range "
              f"[{np.percentile(diff, 2.5):+.4f}, {np.percentile(diff, 97.5):+.4f}], "
              f"within target in {(diff >= -prof['max_map_drop']).mean():.0%} of resamples")
        # The fair rival: pick first/reference model at RANDOM, mixed to cost the same as the router.
        lo, hi = costs[rcfg["first"]], costs[ref]
        q = (cost - lo) / (hi - lo)
        if 0 <= q <= 1:
            mix = lambda: np.where(rng.random(len(files)) < q, ref, rcfg["first"])
            gap = mp - np.mean([map_of(mix(), all_idx) for _ in range(10)])
            d = [map_of(picks, b) - map_of(mix(), b) for b in boots]
            lo95, hi95 = np.percentile(d, 2.5), np.percentile(d, 97.5)
            print(f"  router - random {rcfg['first']}/{ref} mix of the same cost: {gap:+.4f}, 95% range "
                  f"[{lo95:+.4f}, {hi95:+.4f}] -> "
                  f"{'better than random' if lo95 > 0 else 'worse than random' if hi95 < 0 else 'NOT distinguishable from random'}")
        print()


if __name__ == "__main__":
    main()
