"""Measure everything in docs/metrics_plan.md on THIS machine, the same way on the Mac, the Pi CPU and
the Pi + Hailo, so the three reports line up.

Results go to runs/metrics/<label>/ : results.json (all numbers), timeline.jsonl (phase start/end times,
for matching a power log), samples.jsonl (RAM/CPU/GPU-memory/temperature every 0.5 s), *.pkl caches.
Each phase is saved as soon as it finishes; re-running skips finished phases (use --redo NAME to repeat).
Then: python metrics_report.py runs/metrics/<label>

Usage (with the venv active):
    python measure.py --config mac                         # everything (Mac: ~2.5 h)
    python measure.py --config mac --phases info bench_detect bench_accuracy
    python measure.py --config pi_cpu --label pi_cpu --models n s m l --robust-images 100 --robust-models n s \
        --soak-min 15 --ref runs/metrics/mac                # Pi CPU (x is too slow there)
    python measure.py --config mac --power-log runs/metrics/power_mac.txt --phases summary   # attach Mac power

Phases (in order): info, idle_baseline, bench_detect, bench_accuracy, router_bench, extra_sets, consistency,
speed, cold_start, imgsz_accuracy, router_live, robustness, video, soak, summary.
"""

import argparse
import json
import pickle
import shutil
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np

from yolo_router import load_config, make_detector
from yolo_router.detections import Detections
from yolo_router.metrics import accuracy as A
from yolo_router.metrics import routing as RT
from yolo_router.metrics import system as SY

PHASES = ["info", "idle_baseline", "bench_detect", "bench_accuracy", "router_bench", "extra_sets", "consistency",
          "speed", "cold_start", "imgsz_accuracy", "router_live", "robustness", "video", "soak", "summary"]
EVAL_CONF = 0.001
BENCH_DIR = Path("runs/bench500")
CLIPS = ["videos/simple.mp4", "videos/cluttered.mp4", "videos/lab_trial.MOV"]
PEAK_GFLOPS = {"mps": 2290.0, "cpu_pi": 153.6, "hailo8l": 13000.0}   # M1 7-core GPU FP32; Pi 5 4xA76 FP32; Hailo-8L INT8
CORRUPTIONS = {"blur": [1, 2, 4], "dark": [0.6, 0.35, 0.15], "noise": [10, 25, 50], "jpeg": [50, 20, 5], "lowres": [2, 4, 8]}


# ---------------------------------------------------------------- helpers
def stats(v):
    v = np.asarray(v, float)
    if len(v) == 0:
        return None
    return {"n": int(len(v)), "mean": float(v.mean()), "median": float(np.median(v)), "std": float(v.std()),
            "min": float(v.min()), "p90": float(np.percentile(v, 90)), "p95": float(np.percentile(v, 95)),
            "p99": float(np.percentile(v, 99)), "max": float(v.max())}


def sync(device):
    if device == "mps":
        import torch
        torch.mps.synchronize()


def timed_predict(detector, image, model, conf=EVAL_CONF):
    """One honest detect() plus Ultralytics' own pre/inference/post split (on MPS the split under-counts
    inference because the GPU runs asynchronously; 'residual' is the part only the honest clock sees)."""
    m = detector._model(model)
    t0 = time.perf_counter()
    r = m.predict(image, device=detector.device, imgsz=detector.imgsz, conf=conf, iou=detector.iou, verbose=False)[0]
    sync(detector.device)
    total = (time.perf_counter() - t0) * 1000
    b = r.boxes
    d = Detections(b.xyxy.cpu().numpy().astype(np.float32), b.conf.cpu().numpy().astype(np.float32),
                   b.cls.cpu().numpy().astype(int), r.names, model, total, tuple(r.orig_shape))
    sp = dict(r.speed)
    sp["residual"] = max(0.0, total - sum(sp.values()))
    return d, total, sp, r


def ensure_bench():
    """The fixed 500-image set used on every platform: first 500 COCO holdout images + their labels."""
    gt_path = BENCH_DIR / "gt.json"
    if not gt_path.exists():
        src = Path("runs/eval/coco_2000_seed3_holdout.pkl")
        if not src.exists():
            raise SystemExit(f"{gt_path} missing; build it on the Mac (needs {src}) and copy runs/bench500 here")
        c = pickle.loads(src.read_bytes())
        files = c["files"][:500]
        (BENCH_DIR / "images").mkdir(parents=True, exist_ok=True)
        for f in files:
            shutil.copy2(Path("~/datasets/coco/val2017").expanduser() / f, BENCH_DIR / "images" / f)
        gt_path.write_text(json.dumps({"files": files, "source": "coco val2017, coco_2000_seed3_holdout first 500",
                                       "gt": {f: {"xyxy": c["gt"][f][0].tolist(), "cls": c["gt"][f][1].tolist()} for f in files}}))
    g = json.loads(gt_path.read_text())
    gt = {f: (np.array(v["xyxy"], np.float32).reshape(-1, 4), np.array(v["cls"], int)) for f, v in g["gt"].items()}
    return g["files"], gt


_IMAGES = {}


def bench_images(files):
    if not _IMAGES:
        for f in files:
            _IMAGES[f] = cv2.imread(str(BENCH_DIR / "images" / f))
    return _IMAGES


def corrupt(img, kind, level, seed):
    if kind == "blur":
        return cv2.GaussianBlur(img, (0, 0), level)
    if kind == "dark":
        return np.clip(img.astype(np.float32) * level, 0, 255).astype(np.uint8)
    if kind == "noise":
        n = np.random.default_rng(seed).normal(0, level, img.shape)
        return np.clip(img.astype(np.float32) + n, 0, 255).astype(np.uint8)
    if kind == "jpeg":
        return cv2.imdecode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, level])[1], cv2.IMREAD_COLOR)
    if kind == "lowres":
        h, w = img.shape[:2]
        small = cv2.resize(img, (max(1, w // level), max(1, h // level)), interpolation=cv2.INTER_AREA)
        return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    raise ValueError(kind)


def drop_sim(ms, camera_fps=30.0, n_frames=None):
    """Live camera at camera_fps: while busy, new frames pile up and only the latest is used.
    Returns the share of camera frames never processed."""
    dt = 1000.0 / camera_fps
    n = n_frames or len(ms)
    t_free, i, done = 0.0, 0, 0
    while i < n:
        start = max(t_free, i * dt)
        i = max(i, int(start // dt))
        if i >= n:
            break
        t_free = start + ms[done % len(ms)]
        done += 1
        i += 1
    return 1 - done / n


def temporal(frames, conf=0.25):
    """Box flicker and count stability between consecutive frames (no labels needed)."""
    blink = total = 0
    dcount = []
    for t in range(len(frames)):
        a = frames[t].above(conf)
        total += len(a)
        if t:
            dcount.append(abs(len(a) - len(frames[t - 1].above(conf))))
        if 0 < t < len(frames) - 1 and len(a):
            seen = np.zeros(len(a), bool)
            for nb in (frames[t - 1].above(conf), frames[t + 1].above(conf)):
                if len(nb):
                    iou = A.box_iou(a.xyxy, nb.xyxy) * (a.cls[:, None] == nb.cls[None, :])
                    seen |= iou.max(1) >= 0.5
            blink += int((~seen).sum())
    return {"boxes_per_frame": total / max(len(frames), 1), "flicker_rate": blink / max(total, 1),
            "count_change_per_frame": float(np.mean(dcount)) if dcount else 0.0}


def track_stats(frames, conf=0.25):
    from yolo_router.tracking import IoUTracker
    tr = IoUTracker(0.3, 10)
    life, cls_hist = {}, {}
    for t, d in enumerate(frames):
        a = d.above(conf)
        for k, track in enumerate(tr.update(a, t)):
            life[track.tid] = life.get(track.tid, 0) + 1
            cls_hist.setdefault(track.tid, set()).add(int(a.cls[k]))
    L = np.array(list(life.values())) if life else np.zeros(1)
    return {"tracks": len(life), "mean_track_frames": float(L.mean()), "short_tracks_lt3": float((L < 3).mean()),
            "tracks_with_class_change": float(np.mean([len(v) > 1 for v in cls_hist.values()])) if cls_hist else 0.0}


def gflops_table(models):
    from ultralytics import YOLO
    from ultralytics.utils.torch_utils import get_flops, get_num_params
    out = {}
    for m in models:
        p = Path(f"yolo26{m}.pt")
        if p.exists():
            net = YOLO(str(p)).model
            out[m] = {"params_m": round(get_num_params(net) / 1e6, 2), "gflops_640": round(get_flops(net, 640), 2),
                      "pt_mb": round(p.stat().st_size / 2**20, 1)}
    return out


COLD = r"""
import json, resource, sys, time
t0 = time.perf_counter()
import torch
t1 = time.perf_counter()
import cv2
from yolo_router import load_config, make_detector
cfg = load_config(sys.argv[1]); model = sys.argv[2]; paths = json.loads(sys.argv[3])
det = make_detector(cfg)
t2 = time.perf_counter()
det._model(model)
t3 = time.perf_counter()
imgs = [cv2.imread(p) for p in paths]
a = det.detect(imgs[0], model, conf=0.25).ms
t4 = time.perf_counter()
b = det.detect(imgs[1], model, conf=0.25).ms
for im in imgs:
    det.detect(im, model, conf=0.25)
r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
peak_mb = r / 2**20 if sys.platform == "darwin" else r / 1024
out = {"import_torch_s": t1 - t0, "import_rest_s": t2 - t1, "load_model_s": t3 - t2, "first_image_ms": a,
       "first_total_s": t4 - t0, "second_image_ms": b, "peak_rss_mb": peak_mb}
if cfg.get("device") == "mps":
    out["mps_driver_mb"] = torch.mps.driver_allocated_memory() / 2**20
print("RESULT" + json.dumps(out))
"""


CONC = r"""
import json, sys, time
import cv2, numpy as np
from yolo_router import load_config, make_detector
cfg = load_config(sys.argv[1]); model = sys.argv[2]; paths = json.loads(sys.argv[3]); t_go = float(sys.argv[4])
det = make_detector(cfg)
imgs = [cv2.imread(p) for p in paths]
for im in imgs[:5]:
    det.detect(im, model)
while time.time() < t_go:
    time.sleep(0.001)
start = time.time()
ms = [det.detect(im, model).ms for im in imgs]
print("RESULT" + json.dumps({"model": model, "start": start, "end": time.time(), "ms_median": float(np.median(ms))}))
"""


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description="Measure every project metric on this machine.")
    ap.add_argument("--config", default="mac")
    ap.add_argument("--label", help="output folder name (default: config name)")
    ap.add_argument("--models", nargs="*", help="models to measure (default: all in config)")
    ap.add_argument("--phases", nargs="*", default=PHASES)
    ap.add_argument("--redo", nargs="*", default=[], help="phases to repeat even if already saved")
    ap.add_argument("--images", type=int, default=500, help="bench images to use (<=500)")
    ap.add_argument("--speed-images", type=int, default=100)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--robust-images", type=int, default=500)
    ap.add_argument("--robust-models", nargs="*")
    ap.add_argument("--size-models", nargs="*", help="models for 320/480 accuracy (default: all)")
    ap.add_argument("--video-frames", type=int, default=0, help="max frames per clip (0 = all)")
    ap.add_argument("--soak-min", type=float, default=30)
    ap.add_argument("--idle-s", type=float, default=60)
    ap.add_argument("--ref", help="another platform's runs/metrics/<label> folder to compare against (group B)")
    ap.add_argument("--power-log", help="Mac powermetrics text log to attach in the summary phase")
    ap.add_argument("--peak", type=float, help="peak GFLOPS of this device (default by device)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    label = args.label or args.config
    out = Path("runs/metrics") / label
    out.mkdir(parents=True, exist_ok=True)
    res_path = out / "results.json"
    results = json.loads(res_path.read_text()) if res_path.exists() else {}
    models = args.models or list(cfg["models"])
    device = cfg.get("device", "cpu") if cfg["backend"] != "hailo" else "hailo"
    peak = args.peak or PEAK_GFLOPS.get("mps" if device == "mps" else "hailo8l" if device == "hailo" else "cpu_pi")

    sampler = SY.Sampler(out / "samples.jsonl", mps=(device == "mps"))
    sampler.start()
    tl = SY.Timeline(out / "timeline.jsonl", sampler)
    detector = make_detector(cfg)

    def save(key, value):
        results[key] = value
        res_path.write_text(json.dumps(results, indent=1, default=float))

    def todo(p):
        return p in args.phases and (p not in results or p in args.redo)

    files, gt = ensure_bench()
    files = files[:args.images]
    bench_pkl = out / "bench_dets.pkl"

    def bench_cache():
        return pickle.loads(bench_pkl.read_bytes())

    def costs():
        bd = results.get("bench_detect", {})
        return {m: bd[m]["ms"]["median"] for m in bd if isinstance(bd.get(m), dict) and "ms" in bd[m]}

    # ---------------- info
    if todo("info"):
        with tl.phase("info"):
            save("info", {"system": SY.system_info(cfg), "label": label, "config": args.config, "models": models,
                          "disk_mb": SY.disk_footprint("."), "complexity": gflops_table(models), "peak_gflops": peak,
                          "bench": {"images": len(files), "dir": str(BENCH_DIR)}})

    # ---------------- idle baseline (for power and temperature)
    if todo("idle_baseline"):
        with tl.phase("idle_baseline"):
            time.sleep(args.idle_s)
        save("idle_baseline", {"seconds": args.idle_s})

    # ---------------- bench_detect: every model on the 500 images, eval conf, honest timing
    if todo("bench_detect"):
        imgs = bench_images(files)
        cache = bench_cache() if bench_pkl.exists() else {"files": files, "gt": gt, "dets": {}}
        summary = {}
        decode = []
        for f in files[:50]:
            t0 = time.perf_counter()
            cv2.imread(str(BENCH_DIR / "images" / f))
            decode.append((time.perf_counter() - t0) * 1000)
        summary["decode_ms"] = stats(decode)
        summary.update({k: v for k, v in results.get("bench_detect", {}).items() if k in cache["dets"]})
        for m in models:
            if m in cache["dets"] and m in summary and "bench_detect" not in args.redo:
                continue
            with tl.phase(f"detect_{m}", items=len(files), model=m):
                for f in files[:args.warmup]:
                    detector.detect(imgs[f], m, conf=EVAL_CONF)
                dets = {}
                for f in files:
                    dets[f] = detector.detect(imgs[f], m, conf=EVAL_CONF)
            cache["dets"][m] = dets
            ms = [dets[f].ms for f in files]
            nb = [len(dets[f].above(0.25)) for f in files]
            rho = float(np.corrcoef(np.argsort(np.argsort(ms)), np.argsort(np.argsort(nb)))[0, 1]) if np.std(nb) else None
            summary[m] = {"ms": stats(ms), "boxes_per_image_at_0.25": float(np.mean(nb)),
                          "latency_vs_objects_spearman": rho,
                          "ms_few_objects(<=2)": float(np.median([a for a, b in zip(ms, nb) if b <= 2])) if any(b <= 2 for b in nb) else None,
                          "ms_many_objects(>=10)": float(np.median([a for a, b in zip(ms, nb) if b >= 10])) if any(b >= 10 for b in nb) else None}
            bench_pkl.write_bytes(pickle.dumps(cache))
            save("bench_detect", summary)

    # ---------------- bench_accuracy (offline)
    if todo("bench_accuracy"):
        with tl.phase("bench_accuracy"):
            c = bench_cache()
            shapes = {f: c["dets"][models[0]][f].image_shape for f in files}
            acc = {"dataset": A.describe_dataset(files, gt, shapes)}
            cx = results.get("info", {}).get("complexity", {})
            for m in models:
                if m not in c["dets"]:
                    continue
                a = A.full_accuracy(c["dets"][m], files, gt, op=cfg.get("conf", 0.25))
                ms = costs().get(m)
                g = cx.get(m, {}).get("gflops_640")
                mp = a["ultralytics"]["map50_95"]
                a["efficiency"] = {"map_per_100ms": mp / ms * 100 if ms else None, "map_per_10gflops": mp / g * 10 if g else None,
                                   "achieved_gflops_per_s": g / (ms / 1000) if g and ms else None,
                                   "utilisation_of_peak": g / (ms / 1000) / peak if g and ms and peak else None}
                acc[m] = a
            save("bench_accuracy", acc)

    # ---------------- router_bench (offline)
    if todo("router_bench"):
        with tl.phase("router_bench"):
            c = bench_cache()
            gf = {m: v["gflops_640"] for m, v in results.get("info", {}).get("complexity", {}).items()}
            save("router_bench", RT.router_analysis(c["dets"], files, gt, cfg, costs(), gf))

    # ---------------- extra_sets: the big labelled caches (Mac only, if present)
    if todo("extra_sets"):
        extra = {}
        gf = {m: v["gflops_640"] for m, v in results.get("info", {}).get("complexity", {}).items()}
        for name, path in (("coco_holdout_2000", "runs/eval/coco_2000_seed3_holdout.pkl"), ("voc2007_4952", "runs/eval/voc07_4952_seed0.pkl")):
            p = Path(path)
            if not p.exists():
                continue
            with tl.phase(f"extra_{name}"):
                c = pickle.loads(p.read_bytes())
                shapes = {f: c["dets"]["s"][f].image_shape for f in c["files"]}
                e = {"dataset": A.describe_dataset(c["files"], c["gt"], shapes)}
                for m in [m for m in models if m in c["dets"]]:
                    e[m] = A.full_accuracy(c["dets"][m], c["files"], c["gt"], op=cfg.get("conf", 0.25))
                e["router"] = RT.router_analysis(c["dets"], c["files"], c["gt"], cfg, costs(), gf)
                extra[name] = e
            save("extra_sets", extra)
        if not extra:
            save("extra_sets", {"skipped": "no cached labelled sets on this machine"})

    # ---------------- consistency vs another platform (group B)
    if todo("consistency"):
        if args.ref and (Path(args.ref) / "bench_dets.pkl").exists():
            with tl.phase("consistency"):
                c, r = bench_cache(), pickle.loads((Path(args.ref) / "bench_dets.pkl").read_bytes())
                ref_res = json.loads((Path(args.ref) / "results.json").read_text())
                cons = {"ref": args.ref}
                for m in models:
                    if m in c["dets"] and m in r["dets"]:
                        cons[m] = A.consistency(c["dets"][m], r["dets"][m], files, op=cfg.get("conf", 0.25))
                        cons[m]["map_this"] = results["bench_accuracy"][m]["ultralytics"]["map50_95"]
                        cons[m]["map_ref"] = ref_res["bench_accuracy"][m]["ultralytics"]["map50_95"]
                        cons[m]["map_diff"] = cons[m]["map_this"] - cons[m]["map_ref"]
                from yolo_router.router import features, score
                rc = cfg["router"]
                fm = rc["first"]
                if fm in c["dets"] and fm in r["dets"]:
                    s_this = np.array([score(features(c["dets"][fm][f], rc), rc) for f in files])
                    s_ref = np.array([score(features(r["dets"][fm][f], rc), rc) for f in files])
                    t = rc["levels"][-1]["threshold"]
                    cons["router_decisions_same"] = float(((s_this >= t) == (s_ref >= t)).mean())
                    cons["escalation_this"] = float((s_this >= t).mean())
                    cons["escalation_ref"] = float((s_ref >= t).mean())
                save("consistency", cons)
        else:
            save("consistency", {"skipped": "no --ref given (this platform is the reference)"})

    # ---------------- speed (groups D, B5)
    if todo("speed"):
        imgs = bench_images(files)
        sub = [imgs[f] for f in files[:args.speed_images]]
        sp = dict(results.get("speed", {}))      # keep finished parts when the phase is repeated
        for m in models:
            if m in sp:
                continue
            with tl.phase(f"speed_{m}", items=len(sub) * args.reps, model=m):
                for im in sub[:args.warmup]:
                    timed_predict(detector, im, m, 0.25)
                tot, parts = [], {"preprocess": [], "inference": [], "postprocess": [], "residual": []}
                for _ in range(args.reps):
                    for im in sub:
                        _, t, s, _ = timed_predict(detector, im, m, 0.25)
                        tot.append(t)
                        for k in parts:
                            parts[k].append(s.get(k, 0.0))
                # drawing + saving one result (what detect.py does)
                dr = []
                tmp = out / "_draw.jpg"
                for im in sub[:20]:
                    _, _, _, r = timed_predict(detector, im, m, 0.25)
                    t0 = time.perf_counter()
                    cv2.imwrite(str(tmp), r.plot())
                    dr.append((time.perf_counter() - t0) * 1000)
                tmp.unlink(missing_ok=True)
                sp[m] = {"total_ms": stats(tot), "fps": 1000 / float(np.median(tot)),
                         "breakdown_median_ms": {k: float(np.median(v)) for k, v in parts.items()},
                         "draw_and_save_ms": stats(dr)}
            save("speed", sp)
        # model switching (D4)
        rc = cfg["router"]
        a_, b_ = rc["first"], rc["levels"][-1]["model"]
        if a_ in models and b_ in models and "switch" not in sp:
            with tl.phase("speed_switch"):
                n = min(50, len(sub))
                rep_a = [detector.detect(sub[i], a_, conf=0.25).ms for i in range(n)]
                rep_b = [detector.detect(sub[i], b_, conf=0.25).ms for i in range(n)]
                alt_a, alt_b = [], []
                for i in range(n):
                    alt_a.append(detector.detect(sub[i], a_, conf=0.25).ms)
                    alt_b.append(detector.detect(sub[i], b_, conf=0.25).ms)
                sp["switch"] = {"models": [a_, b_], f"{a_}_repeated_ms": float(np.median(rep_a)), f"{a_}_after_switch_ms": float(np.median(alt_a)),
                                f"{b_}_repeated_ms": float(np.median(rep_b)), f"{b_}_after_switch_ms": float(np.median(alt_b)),
                                f"{a_}_slowdown": float(np.median(alt_a) / np.median(rep_a) - 1),
                                f"{b_}_slowdown": float(np.median(alt_b) / np.median(rep_b) - 1)}
            save("speed", sp)
        # batching (D5)
        if cfg["backend"] == "ultralytics" and "imgsz_latency_ms" not in sp:
            bt = {}
            with tl.phase("speed_batch"):
                n = (min(96, len(sub)) // 8) * 8
                for m in models:
                    mdl = detector._model(m)
                    bt[m] = {}
                    for bs in (1, 4, 8):
                        mdl.predict(sub[:bs], device=detector.device, imgsz=detector.imgsz, conf=0.25, verbose=False)
                        sync(detector.device)
                        t0 = time.perf_counter()
                        for i in range(0, n, bs):
                            mdl.predict(sub[i:i + bs], device=detector.device, imgsz=detector.imgsz, conf=0.25, verbose=False)
                        sync(detector.device)
                        bt[m][f"batch{bs}_ms_per_image"] = (time.perf_counter() - t0) * 1000 / n
            sp["batch"] = bt
            save("speed", sp)
            # input size (D6, latency only; accuracy in imgsz_accuracy)
            sz = {}
            with tl.phase("speed_imgsz"):
                for m in models:
                    sz[m] = {}
                    for s in (320, 480, 640):
                        mdl = detector._model(m)
                        for im in sub[:5]:
                            mdl.predict(im, device=detector.device, imgsz=s, conf=0.25, verbose=False)
                        ts = []
                        for im in sub[:50]:
                            t0 = time.perf_counter()
                            mdl.predict(im, device=detector.device, imgsz=s, conf=0.25, verbose=False)
                            sync(detector.device)
                            ts.append((time.perf_counter() - t0) * 1000)
                        sz[m][str(s)] = float(np.median(ts))
            sp["imgsz_latency_ms"] = sz
            save("speed", sp)
        # two models at once (D10): two separate processes (threads sharing one GPU crash Metal on the Mac)
        if a_ in models and b_ in models and "speedup" not in sp.get("concurrent", {}):
            with tl.phase("speed_concurrent"):
                n = min(40, len(sub))
                paths = json.dumps([str(BENCH_DIR / "images" / f) for f in files[:n]])
                t_go = time.time() + 25          # both processes load + warm up, then start together
                procs = [subprocess.Popen([sys.executable, "-c", CONC, args.config, mm, paths, str(t_go)],
                                          stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) for mm in (a_, b_)]
                comm = [pr.communicate() for pr in procs]
                outs = [c[0] for c in comm]
                got = [json.loads(o.split("RESULT")[-1]) for o in outs if "RESULT" in o]
                med = {m: sp[m]["total_ms"]["median"] for m in (a_, b_) if m in sp}
                if len(got) == 2:
                    par = max(g["end"] for g in got) - t_go
                    seq = n * (med.get(a_, 0) + med.get(b_, 0)) / 1000
                    sp["concurrent"] = {"method": "two processes", "models": [a_, b_], "images_each": n,
                                        "parallel_wall_s": par, "sequential_estimate_s": seq, "speedup": seq / par,
                                        "per_process_ms_median": {g["model"]: g["ms_median"] for g in got},
                                        "late_start_s": max(g["start"] for g in got) - t_go}
                else:
                    sp["concurrent"] = {"error": "a process failed", "stderr": [c[1][-600:] for c in comm]}
            save("speed", sp)
        # determinism (B5)
        with tl.phase("determinism"):
            m = cfg["router"]["first"] if cfg["router"]["first"] in models else models[0]
            diffs, same = [], 0
            for im in sub[:20]:
                x, y = detector.detect(im, m, conf=0.25), detector.detect(im, m, conf=0.25)
                if len(x) == len(y) and (x.cls == y.cls).all():
                    same += 1
                    if len(x):
                        diffs.append(float(max(np.abs(x.xyxy - y.xyxy).max(), np.abs(x.conf - y.conf).max())))
            sp["determinism"] = {"model": m, "images": 20, "identical_box_sets": same / 20,
                                 "max_numeric_diff": max(diffs) if diffs else 0.0}
        save("speed", sp)

    # ---------------- cold start + peak memory per model, each in a fresh process (D3, G1)
    if todo("cold_start"):
        cs = {}
        paths = json.dumps([str(BENCH_DIR / "images" / f) for f in files[:50]])
        for m in models:
            with tl.phase(f"cold_{m}", model=m):
                p = subprocess.run([sys.executable, "-c", COLD, args.config, m, paths], capture_output=True, text=True,
                                   cwd=str(Path.cwd()))
                line = [x for x in p.stdout.splitlines() if x.startswith("RESULT")]
                cs[m] = json.loads(line[0][6:]) if line else {"error": p.stderr[-500:]}
            save("cold_start", cs)

    # ---------------- accuracy at other input sizes (D6/A)
    if todo("imgsz_accuracy"):
        if cfg["backend"] != "ultralytics":
            save("imgsz_accuracy", {"skipped": "fixed input size (compiled model)"})
        else:
            imgs = bench_images(files)
            ia = {}
            for s in (320, 480):
                c2 = dict(cfg, imgsz=s)
                det2 = make_detector(c2)
                ia[str(s)] = {}
                for m in args.size_models or models:
                    with tl.phase(f"imgsz{s}_{m}", items=len(files), model=m):
                        det2.warmup(m)
                        d = {f: det2.detect(imgs[f], m, conf=EVAL_CONF) for f in files}
                    u = A.ultralytics_map(d, files, gt)
                    cm = A.coco_metrics(d, files, gt)
                    ia[str(s)][m] = {"map50_95": u["map50_95"], "map50": u["map50"], "AP_small": cm["AP_small"],
                                     "AP_large": cm["AP_large"], "ms": stats([d[f].ms for f in files])}
                    save("imgsz_accuracy", ia)

    # ---------------- live router (D8)
    if todo("router_live"):
        from yolo_router.router import Router
        imgs = bench_images(files)
        rl = {}
        ref = cfg["profiles"]["photo"]["reference_model"]
        router = Router(cfg, detector)
        router.warmup()
        with tl.phase("router_live_sequential", items=len(files)):
            seq = {f: router.route(imgs[f], conf=EVAL_CONF) for f in files}
        with tl.phase("router_live_batched", items=len(files)):
            bat = {}
            for i in range(0, len(files), 50):
                chunk = files[i:i + 50]
                for f, d in zip(chunk, router.route_batch([imgs[f] for f in chunk], conf=EVAL_CONF)):
                    bat[f] = d
        if ref in models:
            with tl.phase(f"router_live_always_{ref}", items=len(files)):
                detector.warmup(ref)
                alw = {f: detector.detect(imgs[f], ref, conf=EVAL_CONF) for f in files}
        for name, d in (("sequential", seq), ("batched", bat)) + ((("always_" + ref, alw),) if ref in models else ()):
            ms = [x.extra.get("router_ms", x.ms) for x in d.values()]
            rl[name] = {"map50_95": A.ultralytics_map(d, files, gt)["map50_95"], "ms": stats(ms),
                        "escalated": float(np.mean([x.extra.get("escalated_to") is not None for x in d.values()])) if name != "always_" + ref else None}
        save("router_live", rl)

    # ---------------- robustness (A17)
    if todo("robustness"):
        from yolo_router.router import features, score
        imgs = bench_images(files)
        rf = files[:args.robust_images]
        rm = args.robust_models or models
        rc = cfg["router"]
        rb = results.get("robustness", {}) if "robustness" not in args.redo else {}
        for kind, levels in CORRUPTIONS.items():
            for lv in levels:
                key = f"{kind}_{lv}"
                if key in rb:
                    continue
                with tl.phase(f"robust_{key}", items=len(rf) * len(rm)):
                    d = {m: {} for m in rm}
                    for i, f in enumerate(rf):
                        im = corrupt(imgs[f], kind, lv, i)
                        for m in rm:
                            d[m][f] = detector.detect(im, m, conf=EVAL_CONF)
                row = {}
                for m in rm:
                    u = A.ultralytics_map(d[m], rf, gt)
                    row[m] = {"map50_95": u["map50_95"], "map50": u["map50"]}
                fm, bm = rc["first"], rc["levels"][-1]["model"]
                if fm in d and bm in d:
                    t = rc["levels"][-1]["threshold"]
                    s = {f: score(features(d[fm][f], rc), rc) for f in rf}
                    picks = {f: (d[bm][f] if s[f] >= t else d[fm][f]) for f in rf}
                    row["router"] = {"map50_95": A.ultralytics_map(picks, rf, gt)["map50_95"],
                                     "escalated": float(np.mean([s[f] >= t for f in rf]))}
                rb[key] = row
                save("robustness", rb)

    # ---------------- video (group E)
    if todo("video"):
        from yolo_router.video_router import VideoRouter
        vd = results.get("video", {}) if "video" not in args.redo else {}
        target = cfg["profiles"]["video"]["target_fps"]
        ref_dir = Path(args.ref) if args.ref else None
        for clip in CLIPS:
            if not Path(clip).exists() or Path(clip).stem in vd:
                continue
            stem = Path(clip).stem
            vpkl = out / f"video_{stem.replace(' ', '_')}.pkl"
            vc = {"dets": {}}
            row = {}
            for m in models + ["router"]:
                with tl.phase(f"video_{stem}_{m}", model=m):
                    cap = cv2.VideoCapture(clip)
                    fps_src = cap.get(cv2.CAP_PROP_FPS) or 30
                    vr = None
                    if m == "router":
                        vr = VideoRouter(cfg, detector)
                        vr.warmup()
                    else:
                        detector.warmup(m)
                    frames, ms, dec = [], [], []
                    while not args.video_frames or len(frames) < args.video_frames:
                        t0 = time.perf_counter()
                        ok, fr = cap.read()
                        dec.append((time.perf_counter() - t0) * 1000)
                        if not ok:
                            break
                        t0 = time.perf_counter()
                        d = vr.step(fr, out_conf=EVAL_CONF) if vr else detector.detect(fr, m, conf=EVAL_CONF)
                        ms.append((time.perf_counter() - t0) * 1000)
                        frames.append(d)
                    cap.release()
                vc["dets"][m] = frames
                ms_s = ms[1:] if len(ms) > 1 else ms
                e = {"frames": len(frames), "source_fps": fps_src, "ms": stats(ms_s), "fps": 1000 / float(np.mean(ms_s)),
                     "decode_ms": stats(dec[1:]), "jitter_ms": float(np.std(ms_s))}
                for fps_t in sorted({15.0, 30.0, float(target)}):
                    e[f"miss_rate_at_{int(fps_t)}fps"] = float(np.mean(np.array(ms_s) > 1000 / fps_t))
                    e[f"dropped_at_camera_{int(fps_t)}fps"] = drop_sim(ms_s, fps_t)
                e["temporal"] = temporal(frames)
                e["tracking"] = track_stats(frames)
                if vr:
                    log = vr.log[1:]
                    e["big_share"] = float(np.mean([x["big"] for x in log])) if log else None
                    e["max_lag_ms"] = float(max(x["lag_ms"] for x in log)) if log else None
                    e["budget_ms"] = vr.budget_ms
                row[m] = e
            # agreement with a reference model (pseudo-labels): the Mac's x if --ref, else this machine's x
            ref_frames, ref_name = None, None
            if ref_dir and (ref_dir / vpkl.name).exists():
                ref_frames, ref_name = pickle.loads((ref_dir / vpkl.name).read_bytes())["dets"].get("x"), f"{ref_dir.name} x"
            elif "x" in vc["dets"]:
                ref_frames, ref_name = vc["dets"]["x"], "x (this machine)"
            if ref_frames:
                keys = list(range(min(len(ref_frames), *(len(v) for v in vc["dets"].values()))))
                pg = {k: (ref_frames[k].above(0.5).xyxy, ref_frames[k].above(0.5).cls) for k in keys}
                for m, fr in vc["dets"].items():
                    if m == "x" and ref_name.startswith("x"):
                        continue
                    row[m]["agreement_with_ref"] = A.ultralytics_map({k: fr[k] for k in keys}, keys, pg)["map50_95"]
                row["agreement_ref"] = ref_name + " (conf >= 0.5)"
            vpkl.write_bytes(pickle.dumps(vc))
            vd[stem] = row
            save("video", vd)

    # ---------------- soak (D9, G7, H4, J)
    if todo("soak"):
        from yolo_router.video_router import VideoRouter
        clip = CLIPS[1] if Path(CLIPS[1]).exists() else CLIPS[0]
        vr = VideoRouter(cfg, detector)
        vr.warmup()
        windows, errors = [], 0
        end = time.time() + args.soak_min * 60
        with tl.phase("soak", minutes=args.soak_min):
            cap = cv2.VideoCapture(clip)
            w_start, w_ms, w_big = time.time(), [], 0
            while time.time() < end:
                ok, fr = cap.read()
                if not ok:
                    cap.release()
                    cap = cv2.VideoCapture(clip)
                    continue
                t0 = time.perf_counter()
                try:
                    d = vr.step(fr)
                    w_big += bool(d.extra.get("ran_big"))
                except Exception:
                    errors += 1
                w_ms.append((time.perf_counter() - t0) * 1000)
                if time.time() - w_start >= 10:
                    windows.append({"t_min": round((time.time() - (end - args.soak_min * 60)) / 60, 2), "frames": len(w_ms),
                                    "ms_mean": float(np.mean(w_ms)), "ms_p95": float(np.percentile(w_ms, 95)),
                                    "fps": len(w_ms) / (time.time() - w_start), "big_share": w_big / len(w_ms)})
                    w_start, w_ms, w_big = time.time(), [], 0
            cap.release()
        first = [w["ms_mean"] for w in windows if w["t_min"] <= 2]
        last = [w["ms_mean"] for w in windows if w["t_min"] >= args.soak_min - 2]
        save("soak", {"clip": clip, "minutes": args.soak_min, "errors": errors, "windows": windows,
                      "ms_first_2min": float(np.mean(first)) if first else None, "ms_last_2min": float(np.mean(last)) if last else None,
                      "drift": float(np.mean(last) / np.mean(first) - 1) if first and last else None})

    sampler.stop()
    # ---------------- summary: resources per phase (+ power)
    if "summary" in args.phases:
        timeline = SY.load_jsonl(out / "timeline.jsonl")
        summ = {"resources_by_phase": SY.summarize_samples(SY.load_jsonl(out / "samples.jsonl"), timeline)}
        soak_rows = [r for r in SY.load_jsonl(out / "samples.jsonl") if r["phase"] == "soak"]
        if soak_rows:
            rss = [r["rss_mb"] for r in soak_rows]
            summ["soak_memory_growth_mb"] = float(np.mean(rss[-20:]) - np.mean(rss[:20]))
        if args.power_log:
            summ["power_by_phase"] = SY.power_by_phase(SY.parse_powermetrics(args.power_log), timeline)
        save("summary", summ)
    print(f"\nSaved: {res_path}")


if __name__ == "__main__":
    main()
