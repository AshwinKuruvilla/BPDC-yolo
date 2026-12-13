"""Router-quality metrics (group C of docs/metrics_plan.md), computed offline from cached detections.

All mAP numbers here are the project's main metric (Ultralytics-style mAP50-95, as in final_check.py).
Costs are this platform's measured median ms per model, so the same analysis gives platform-specific
answers on the Mac, the Pi CPU and the Pi + Hailo.
"""

import time

import numpy as np

from ..evaluate import match
from ..router import features, score

MODELS = ["n", "s", "m", "l", "x"]


class Parts:
    """Per-image match results for each model, so any per-image choice of model can be scored fast."""

    def __init__(self, dets, files, gt, models):
        self.files, self.models = files, models
        self.tcls = [gt[f][1] for f in files]
        self.p = {m: [(match(dets[m][f].xyxy, dets[m][f].cls, dets[m][f].conf, *gt[f]), dets[m][f].conf, dets[m][f].cls)
                      for f in files] for m in models}

    def map_of(self, picks, idx=None):
        from ultralytics.utils.metrics import ap_per_class
        idx = np.arange(len(self.files)) if idx is None else idx
        ch = [self.p[picks[i]][i] for i in idx]
        tc = np.concatenate([self.tcls[i] for i in idx])
        if len(tc) == 0:
            return float("nan")
        return float(ap_per_class(np.concatenate([x[0] for x in ch]), np.concatenate([x[1] for x in ch]),
                                  np.concatenate([x[2] for x in ch]), tc)[5].mean())

    def per_image(self, m):
        """Per-image mAP50-95 for model m (NaN for images with no labelled objects)."""
        from ultralytics.utils.metrics import ap_per_class
        out = np.full(len(self.files), np.nan)
        for i in range(len(self.files)):
            if len(self.tcls[i]):
                tp, conf, cls = self.p[m][i]
                out[i] = ap_per_class(tp, conf, cls, self.tcls[i])[5].mean() if len(conf) else 0.0
        return out


def auc(scores, labels):
    """ROC-AUC (probability a random positive scores above a random negative), ties count half."""
    pos, neg = scores[labels], scores[~labels]
    if len(pos) == 0 or len(neg) == 0:
        return None
    order = np.argsort(np.concatenate([pos, neg]), kind="mergesort")
    ranks = np.empty(len(order))
    vals = np.concatenate([pos, neg])[order]
    i = 0
    while i < len(vals):                      # average ranks for ties
        j = i
        while j + 1 < len(vals) and vals[j + 1] == vals[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def router_analysis(dets, files, gt, cfg, costs, gflops=None, boot=200, seed=0):
    """Everything in group C for the configured photo router on one labelled cached set."""
    rcfg = cfg["router"]
    first = rcfg["first"]
    big = rcfg["levels"][-1]["model"]
    ref = cfg["profiles"]["photo"]["reference_model"]
    models = [m for m in MODELS if m in dets]
    if ref not in models:       # e.g. m not compiled for the Hailo-8L: compare against the big model instead
        print(f"reference model {ref!r} not measured here; using {big!r} as the reference")
        ref = big
    parts = Parts(dets, files, gt, models)
    n = len(files)
    rng = np.random.default_rng(seed)

    # C8: router overhead = features + score on the first model's output
    t0 = time.perf_counter()
    feats = [features(dets[first][f].above(0.001), rcfg) for f in files]
    s = np.array([score(x, rcfg) for x in feats])
    overhead_ms = (time.perf_counter() - t0) * 1000 / n

    def picks_at(thr):
        p = np.array([first] * n, dtype=object)
        p[s >= thr] = big          # the configured router has one level (s -> l); highest level = big
        return p

    def cost_of(p):
        return float(np.mean([costs[first] + (costs[x] if x != first else 0) for x in p]))

    def gf_of(p):
        if not gflops:
            return None
        return float(np.mean([gflops[first] + (gflops[x] if x != first else 0) for x in p]))

    base = {m: parts.map_of(np.array([m] * n, dtype=object)) for m in models}
    thr = rcfg["levels"][-1]["threshold"]
    picks = picks_at(thr)
    esc = picks != first
    q = float(esc.mean())
    r_map, r_cost = parts.map_of(picks), cost_of(picks)

    # per-image benefit of the big model (for the oracle, AUC and harm rate)
    gain = parts.per_image(big) - parts.per_image(first)
    has = ~np.isnan(gain)

    def oracle_picks(frac):
        k = int(round(frac * n))
        g = np.where(has, gain, -np.inf)
        p = np.array([first] * n, dtype=object)
        if k:
            p[np.argsort(-g, kind="stable")[:k]] = big
        return p

    def random_picks(frac, other):
        return np.where(rng.random(n) < frac, other, first).astype(object)

    rand_same = np.mean([parts.map_of(random_picks(q, big)) for _ in range(10)])
    orac = parts.map_of(oracle_picks(q))
    # cost-matched random mix of first/reference (the comparison final_check.py reports)
    lo, hi = costs[first], costs[ref]
    qm = (r_cost - lo) / (hi - lo) if hi > lo else None
    rand_ref = np.mean([parts.map_of(random_picks(qm, ref)) for _ in range(10)]) if qm is not None and 0 <= qm <= 1 else None

    # bootstrap intervals
    boots = [rng.integers(0, n, n) for _ in range(boot)]
    d_ref, d_rand = [], []
    ref_picks = np.array([ref] * n, dtype=object)
    for b in boots:
        rm = parts.map_of(picks, b)
        d_ref.append(rm - parts.map_of(ref_picks, b))
        d_rand.append(rm - parts.map_of(random_picks(q, big), b))
    ci = lambda d: [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]

    # C5/C6: does the score pick the images that really benefit?
    lab = gain[has] > 0
    escalated_gain = gain[esc & has]
    score_quality = {
        "auc_score_predicts_gain": auc(s[has], lab),
        "share_images_that_benefit": float(lab.mean()) if has.any() else None,
        "escalated_that_benefit": float((escalated_gain > 0).mean()) if len(escalated_gain) else None,
        "escalated_that_got_worse (harm)": float((escalated_gain < 0).mean()) if len(escalated_gain) else None,
        "escalated_no_change": float((escalated_gain == 0).mean()) if len(escalated_gain) else None,
        "kept_that_would_benefit (missed chances)": float((gain[~esc & has] > 0).mean()) if (~esc & has).any() else None,
    }

    # C2: accuracy-cost curve: fixed models, router at several escalation rates, random and oracle at the same rates
    curve = []
    for frac in np.linspace(0, 1, 11):
        t = np.quantile(s, 1 - frac) if 0 < frac < 1 else (np.inf if frac == 0 else -np.inf)
        p = picks_at(t)
        f_real = float((p != first).mean())
        curve.append({"escalated": f_real, "router_map": parts.map_of(p), "cost_ms": cost_of(p), "gflops": gf_of(p),
                      "random_map": float(np.mean([parts.map_of(random_picks(f_real, big)) for _ in range(5)])),
                      "oracle_map": parts.map_of(oracle_picks(f_real))})

    # C7: savings vs always-reference at the accuracy target
    target = base[ref] - cfg["profiles"]["photo"]["max_map_drop"]
    ok = [c for c in curve if c["router_map"] >= target]
    cheapest_ok = min(ok, key=lambda c: c["cost_ms"]) if ok else None

    return {
        "first": first, "big": big, "reference": ref, "threshold": thr, "images": n,
        "baselines": {m: {"map50_95": base[m], "cost_ms": costs.get(m), "gflops": (gflops or {}).get(m)} for m in models},
        "router": {"map50_95": r_map, "cost_ms": r_cost, "gflops": gf_of(picks), "escalated": q},
        "vs_reference": {"diff": r_map - base[ref], "ci95": ci(d_ref), "saving": 1 - r_cost / costs[ref]},
        "vs_random_same_rate": {"random_map": float(rand_same), "diff": r_map - float(rand_same), "ci95": ci(d_rand)},
        "vs_random_cost_matched_ref_mix": None if rand_ref is None else {"random_map": float(rand_ref), "diff": r_map - float(rand_ref)},
        "oracle_same_rate": {"map50_95": orac, "share_of_oracle_gain_captured":
                             (r_map - rand_same) / (orac - rand_same) if orac > rand_same else None},
        "score_quality": score_quality,
        "overhead_ms_per_image": overhead_ms,
        "score_distribution": {k: float(np.percentile(s, p)) for k, p in
                               (("p10", 10), ("p25", 25), ("median", 50), ("p75", 75), ("p90", 90), ("p99", 99))},
        "curve": curve,
        "target": target, "cheapest_curve_point_meeting_target": cheapest_ok,
    }
