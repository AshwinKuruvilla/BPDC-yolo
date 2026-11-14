"""Tune the video router by replaying cached clips (see cache_video.py), scored against pseudo-labels.

For each candidate setting, the real VideoRouter code runs over every cached frame through a
CachedBackend (saved detections + the real ms measured when caching). Reported per setting:
    pseudo mAP50-95 (agreement with the reference model), mean ms/frame, max lag behind the
    live stream, share of frames that ran the big model.
A setting is "real-time" if mean ms/frame <= the budget AND max lag <= --max-lag.
Leave-one-clip-out: tune on all clips but one, check on the one left out, rotate.

Usage (with the venv active):
    python tune_video.py --clips runs/eval/video_simple.pkl runs/eval/video_cluttered.pkl runs/eval/video_lab_trial.pkl
"""

import argparse
import copy
import itertools
import pickle
import statistics
from pathlib import Path

import numpy as np

from yolo_router import load_config
from yolo_router.backends import CachedBackend
from yolo_router.evaluate import match, pseudo_labels
from yolo_router.video_router import VideoRouter

INF = float("inf")


def simulate(cfg, cache, overrides):
    """Run the VideoRouter over one cached clip. Returns per-frame (tp, conf, cls), targets, and timing."""
    c = copy.deepcopy(cfg)
    c["video_router"] = {**cfg["video_router"], **overrides, "time_source": "measured"}
    big = c["video_router"]["big"]
    c["video_router"]["big_cost_estimate"] = statistics.median(d.ms for d in cache["dets"][big].values())
    r = VideoRouter(c, CachedBackend(c, cache))
    parts, tcls = [], []
    for k in cache["files"]:
        d = r.step(k, out_conf=0.001)
        parts.append((match(d.xyxy, d.cls, d.conf, *cache["gt"][k]), d.conf, d.cls))
        tcls.append(cache["gt"][k][1])
    log = r.log
    return parts, tcls, {"mean_ms": float(np.mean([e["spent_ms"] for e in log])),
                         "max_lag": max(e["lag_ms"] for e in log),
                         "big_share": float(np.mean([e["big"] for e in log]))}


def fixed(cache, model, budget_ms):
    """Baseline: one model on every frame, no router."""
    parts, tcls, lag, ms = [], [], 0.0, []
    for k in cache["files"]:
        d = cache["dets"][model][k]
        parts.append((match(d.xyxy, d.cls, d.conf, *cache["gt"][k]), d.conf, d.cls))
        tcls.append(cache["gt"][k][1])
        ms.append(d.ms)
        lag = max(0.0, lag + d.ms - budget_ms)
    return parts, tcls, {"mean_ms": float(np.mean(ms)), "max_lag": lag, "big_share": 0.0}


def map_of(runs):
    from ultralytics.utils.metrics import ap_per_class
    parts = [p for r in runs for p in r[0]]
    tcls = [t for r in runs for t in r[1]]
    out = ap_per_class(np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts]),
                       np.concatenate([p[2] for p in parts]), np.concatenate(tcls))
    return float(out[5].mean())


def summarise(runs, n_frames):
    w = np.array(n_frames, float) / sum(n_frames)
    return {"map": map_of(runs),
            "mean_ms": float(sum(wi * r[2]["mean_ms"] for wi, r in zip(w, runs))),
            "max_lag": max(r[2]["max_lag"] for r in runs),
            "big_share": float(sum(wi * r[2]["big_share"] for wi, r in zip(w, runs)))}


def main():
    parser = argparse.ArgumentParser(description="Tune the video router on cached clips.")
    parser.add_argument("--config", default="mac")
    parser.add_argument("--clips", nargs="+", required=True)
    parser.add_argument("--ref", default="x:0.5", help="pseudo-label reference MODEL:CONF")
    parser.add_argument("--max-lag", type=float, default=300.0, help="max ms behind the live stream to count as real-time")
    args = parser.parse_args()

    cfg = load_config(args.config)
    budget = 1000.0 / cfg["profiles"]["video"]["target_fps"]
    ref_m, ref_c = args.ref.split(":")
    clips = {Path(p).stem: pseudo_labels(pickle.loads(Path(p).read_bytes()), ref_m, float(ref_c)) for p in args.clips}
    names = list(clips)
    nf = {n: len(clips[n]["files"]) for n in names}
    print(f"Clips: {', '.join(f'{n} ({nf[n]} frames)' for n in names)}; budget {budget:.1f} ms/frame (15 FPS), "
          f"max lag {args.max_lag:.0f} ms; scored against {ref_m} conf >= {ref_c}\n")

    grid = [dict(fast=f, big=b, trigger=t, refresh_frames=r, carry_frames=cf)
            for f, b, t, r, cf in itertools.product(["n", "s"], ["m", "l"], [INF, 2, 4, 6, 8],
                                                    [INF, 10, 20, 40], [0, 10, 30])
            if not (t == INF and r == INF)]
    results = {}
    for name in names:
        for m in ["n", "s", "m", "l"]:
            results[(f"always-{m}", name)] = fixed(clips[name], m, budget)
        for i, g in enumerate(grid):
            results[(i, name)] = simulate(cfg, clips[name], g)
    labels = [f"always-{m}" for m in ["n", "s", "m", "l"]] + list(range(len(grid)))

    def describe(key):
        if isinstance(key, str):
            return key
        g = grid[key]
        t = "never" if g["trigger"] == INF else f">={g['trigger']}"
        r = "never" if g["refresh_frames"] == INF else f"{g['refresh_frames']}f"
        return f"{g['fast']}+{g['big']} trig {t} refresh {r} carry {g['carry_frames']}"

    def ok(s):
        return s["mean_ms"] <= budget and s["max_lag"] <= args.max_lag

    # All clips together
    allsum = {k: summarise([results[(k, n)] for n in names], [nf[n] for n in names]) for k in labels}
    print(f"{'setting':<44} {'pseudo mAP':>10} {'mean ms':>8} {'max lag':>8} {'big %':>6} real-time?")
    for k in [f"always-{m}" for m in ["n", "s", "m", "l"]]:
        s = allsum[k]
        print(f"{describe(k):<44} {s['map']:>10.3f} {s['mean_ms']:>8.1f} {s['max_lag']:>8.0f} {s['big_share']:>6.0%} {'yes' if ok(s) else 'NO'}")
    good = sorted((k for k in labels if not isinstance(k, str) and ok(allsum[k])), key=lambda k: -allsum[k]["map"])
    print("\nBest real-time router settings (all clips):")
    for k in good[:8]:
        s = allsum[k]
        print(f"{describe(k):<44} {s['map']:>10.3f} {s['mean_ms']:>8.1f} {s['max_lag']:>8.0f} {s['big_share']:>6.0%} yes")
    # Effect of tracking: best setting with carry 0 vs with carry
    for cf in [0, 10, 30]:
        sub = [k for k in good if grid[k]["carry_frames"] == cf]
        if sub:
            print(f"  best with carry_frames={cf:<2}: {describe(sub[0])}  mAP {allsum[sub[0]]['map']:.3f}")

    # Leave one clip out
    print("\nLeave-one-clip-out (pick best real-time setting on the other clips, score on this one):")
    for held in names:
        rest = [n for n in names if n != held]
        sums = {k: summarise([results[(k, n)] for n in rest], [nf[n] for n in rest]) for k in labels if not isinstance(k, str)}
        cand = [k for k in sums if ok(sums[k])]
        best = max(cand, key=lambda k: sums[k]["map"])
        h = summarise([results[(best, held)]], [nf[held]])
        base = summarise([results[("always-s", held)]], [nf[held]])
        print(f"  {held:<26} chose [{describe(best)}]: mAP {h['map']:.3f} (always-s {base['map']:.3f}), "
              f"mean {h['mean_ms']:.1f} ms, max lag {h['max_lag']:.0f} ms, big {h['big_share']:.0%}, "
              f"{'real-time' if ok(h) else 'NOT real-time'}")
    if good:
        b = grid[good[0]]
        print("\nFor the config's video_router section:")
        for key in ["fast", "big", "trigger", "refresh_frames", "carry_frames"]:
            v = b[key]
            print(f"  {key}: {'.inf' if v == INF else v}")


if __name__ == "__main__":
    main()
