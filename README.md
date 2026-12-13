# yolo-router

Computer vision project with a professor at BITS Pilani Dubai. The professor's side already has YOLO detection working. **Our job is the router**: a layer around YOLO that picks the model and settings per image to save compute, and also raises accuracy (escalating to a bigger model when results look uncertain, removing duplicate boxes, per-class thresholds, tiling for small objects, checking doubtful boxes, logging hard cases). The professor's exact setup is **not known yet** (as of 2026-10-26), so the router is built against local Ultralytics YOLO26 (n / s / m / l / x) as a stand-in.

**Professor's decisions (2026-11-04):**
- Start building the router. Main aim: pick the best-fitting model size per input to optimise **accuracy vs cost**.
- The router **may** transform images (tiling, resizing, enhancement) and post-process results. Other recommendations are welcome.
- Target hardware: **Raspberry Pi 5 + Raspberry Pi AI HAT+ 2** (Hailo-10H NPU, 40 TOPS INT4, 8 GB on-board RAM, PCIe). Models must be compiled to Hailo **HEF** files: `model.export(format="hailo")` (available in ultralytics 8.4.189), compiled with Hailo Dataflow Compiler **v5.x** (the one for Hailo-10H; v3.x is for Hailo-8/8L). **Compilation needs an x86_64 Linux machine**, not the M1 Mac or the Pi. Quantisation to INT8 costs some accuracy (Ultralytics: YOLO26n keeps ~93% of mAP50; lower `conf` by ~0.05). Calibration needs ~1,024 representative images.
- Consequence: Mac timings don't transfer to the Pi, so the router's cost model must be measured on the Pi itself. Keep the detector behind an interface so `.pt` (Mac) and `.hef` (Pi) backends are swappable.

## Router design decisions (2026-11-07)
- Develop on the Mac, deploy to the Pi later. Workflow: Mac (develop, `.pt`) → GitHub → lab x86 Linux PC (compile `.hef` with Hailo DFC v5.x; the lab has one) → `scp` `.hef` to the Pi → Pi runs router + `.hef`. The Linux PC is only needed when models change (new size, fine-tune, new input size; each `.hef` has a fixed input size, which favours tiling over changing imgsz).
- **Escalation style A (cascade):** always run a cheap first model (originally planned as nano; tuning chose **s** on the Mac), compute an uncertainty score from its output (mid-confidence boxes, cross-class overlaps, many small boxes, crowding), then accept or escalate (bigger model or tiling), then clean up (agnostic NMS, per-class thresholds). Log every decision for tuning and a later learned router (v2). Known blind spot: confident mistakes (e.g. nano's "horse 0.81" on the statue). Of these, the router uses the score and escalation; clean-up was tested and left off by default.
- **Two profiles, same pipeline:**
  - **Video:** maximise accuracy within a time budget (target FPS). Decide every N frames with stickiness, and use the previous frame's result as a free hint. If the big model exceeds the budget, options are a mid-size model, running big every k frames with tracking, or running big in the background.
  - **Photos:** minimise average cost while meeting a target accuracy (relative to an always-one-model baseline).
- All thresholds, costs and budgets live in per-machine config (Mac vs Pi); nothing hard-coded, since quantised `.hef` models shift confidences.
- Evaluate against always-n / always-m / always-x and an oracle "perfect router" (accuracy vs average cost).
- Input type (video vs photos) is not yet confirmed with the professor, so both are supported.
- **Starting targets (config values, adjustable):** photo profile = within ~2% of always-m's mAP at the lowest average cost. Video profile = guaranteed **15 FPS** (66 ms per frame).
- **Video escalation:** preferred is **option 3**: nano on every frame, big model in the background on occasional frames, its results merged in via object tracking (Ultralytics `model.track()`). Fallback is **option 2**: big model every k frames, alternating, with tracking. Both need tracking because the big model's result arrives frames late. Whether the Hailo-10H can run nano and a big model concurrently is unverified and must be tested on the Pi.


## How to run (copy-paste)

**Always first, in every new terminal.** This switches to the project and activates the venv. The prompt should then show `(.venv)`.
```bash
cd ~/yolo-router && source .venv/bin/activate
```
Check that it worked (it should print a path ending in `yolo-router/.venv/bin/python`):
```bash
which python
```

### See boxes on your own photos: `detect.py`
Default: yolo26m on everything in `trialpers/`. Prints every detection, then opens the boxed images in Preview (use the arrow keys to flip through them).
```bash
python detect.py
```
Pick a model size (n = fastest/least accurate … x = slowest/most accurate):
```bash
python detect.py --model yolo26n.pt
```
```bash
python detect.py --model yolo26s.pt
```
```bash
python detect.py --model yolo26l.pt
```
```bash
python detect.py --model yolo26x.pt
```
One image only:
```bash
python detect.py --source trialpers/desk_laptop_phone_clutter.jpg
```
Only keep confident boxes (default is 0.25):
```bash
python detect.py --conf 0.5
```
Don't open Preview (just print and save):
```bash
python detect.py --no-open
```
Options combine, e.g. `python detect.py --model yolo26x.pt --source trialpers/dog_statue_bronze.jpg --conf 0.4`. Full list: `python detect.py --help`.

### Time a model on a video: `video.py`
Prints frames, honest average detect ms/frame, ~FPS, whole-loop time, detections/frame and whether it fits the 15 FPS budget. Saves an annotated copy to `runs/video/<clip>_<model>.mp4`. It uses the `detect()` interface, so it works with any backend (`--config pi` later). `--model` takes `yolo26x.pt` or just `x`; `--no-save` skips writing the video. Clips live in `videos/` (git ignores them): `simple.mp4` is an empty office, `cluttered.mp4` is a film set with people. Both are 720×1280 copies of 4K Pexels clips.
```bash
python video.py --source videos/simple.mp4
```
```bash
python video.py --source videos/cluttered.mp4 --model x
```
**History:** the first version used Ultralytics' `r.speed["inference"]`, which under-counts on MPS because the GPU runs asynchronously (x reported ~20 ms but really took ~158). Fixed on 2026-11-07: real timing on simple.mp4 is now n 25.0 ms (40 FPS) and x 153.9 ms (6.5 FPS).

### Router foundation (step 1) and evaluation (step 2)
`yolo_router/` is the router's package. `backends.py` holds the `detect(image, model)` interface (Ultralytics `.pt` on the Mac; a Hailo `.hef` placeholder for the Pi) with honest wall-clock timing (it waits for the GPU). `detections.py` is the standard result format. `evaluate.py` does mAP scoring matching Ultralytics'. `config.py` plus `configs/mac.yaml` / `configs/pi.yaml` hold all per-machine settings, costs and targets.

Measure each model's real cost on this machine (paste the result into the config's `costs_ms`):
```bash
python benchmark.py
```
Score fixed models on labelled data. Detections are cached in `runs/eval/` so router policies can be simulated offline:
```bash
python evaluate_models.py --dataset coco --n-images 500
```
```bash
python evaluate_models.py --dataset coco128 --n-images 0
```
COCO val2017 lives in `~/datasets/coco/` (`val2017/` images and `annotations/instances_val2017.json`). On coco128 the harness gives n 0.471 / m 0.609 mAP50-95 vs `yolo val`'s 0.485 / 0.617: consistently slightly lower (single-image vs batched preprocessing), fine for comparisons.

### Photo router signal: rare_unsure (current, 2026-11-30)
Photo score `rare_unsure` (2026-11-30): sum over s's boxes (conf >= 0.1) of class weight x c x (1 - c), where the class weight is 1/(how often the class appears in the 3,000 COCO tuning images). Escalate to l at >= 0.7397. COCO holdout: 0.5061 mAP at 59.2 ms, against a random s/m mix of the same cost +0.012 (95% +0.004 to +0.018), and against the old mid_low score at the same cost +0.006 (+0.002 to +0.011). Real clock, 300 holdout photos: 64.5 ms vs 78.4 ms for a random mix of about equal accuracy. Pascal VOC: no clear difference from random (-0.0004, -0.004 to +0.004).

Tried and dropped: fusing s and l boxes (0.5402 vs l alone 0.5403), trees and ridge on box features, s's internal features (2,304 numbers), all no better than rare_unsure. The ceiling (true benefit known) is about +0.037 over random, so most headroom remains. Caveats: the weights suit mAP, which counts all 80 classes equally, and are COCO-specific; another application needs its own weights. The holdout has been looked at several times (never to choose this signal). The video router still uses mid_low. Experiments: `experiments/signal_*.py`.

### Does a signal help on video? Not shown
Video test of the signals (2026-11-30, 3 clips, scored against x, `experiments/video_signal.py`): with the same number of l frames, neither mid_low nor rare_unsure beats running l on every k-th frame or on random frames (l on 20%: every 5th 0.682, random 0.684 sd 0.009, mid_low 0.681, rare_unsure 0.682; always s 0.677, l 0.736). Replayed at 30 FPS with published Hailo speeds, tracked l-when-affordable without any signal gives 0.695-0.706 against 0.690-0.702 for the current settings. Only 3 clips and no human labels, so this can't show a small gain. Video settings unchanged.

### Photo router v1 (step 3) and the optimisation pass (older score: mid_low)
`yolo_router/router.py`: run `first` (s), compute an uncertainty score from its detections, and escalate to a bigger model by threshold. `route(image)` handles one image (and video); `route_batch(images)` makes the same decisions but groups the work to avoid switching models (photos only). All settings are in the config's `router:` section.

**Data splits (COCO val2017, all 5,000 images, no overlaps):** tuning `coco_500_seed0` (500), test `coco_500_seed1_test` (500), final `coco_2000_seed2_final` (2,000), holdout `coco_2000_seed3_holdout` (2,000, untouched until the last check).
```bash
python tune_router.py --tune runs/eval/coco_500_seed0.pkl runs/eval/coco_500_seed1_test.pkl runs/eval/coco_2000_seed2_final.pkl --margin 0.005
```
```bash
python final_check.py --eval runs/eval/coco_2000_seed3_holdout.pkl
```
```bash
python cleanup_experiment.py --tune runs/eval/coco_500_seed0.pkl --eval runs/eval/coco_2000_seed2_final.pkl
```

**Reportable result (holdout, 2026-11-07):** *(see CORRECTION 2026-11-30: savings are vs always-m / tuned-on-clip best)* router (s first, escalate to l when mid_low >= 5.5; tuned on the 3,000 other images with a 0.005 margin) gets **0.507 mAP50-95 at 66.3 ms (cost model) vs always-m 0.517 at 80.6 ms**: **18% cheaper for 0.010 lower mAP** (bootstrap 95% range -0.017 to -0.005; inside the 0.02 target in 100% of resamples). Escalates 28% of images. Real clock on 400 holdout images: always-m 89.9 ms, router one-at-a-time 76.5 ms (15%, varies run to run), **router batched 69.8 ms (22%, steady)**.

**What the optimisation pass found:**
- The first 500-image test set flattered the router: it "tied" m there (0.560 vs 0.559) but was -0.023 on a 2,000-image set, just missing the target. Small test sets and squeezing the threshold to the target line both made it optimistic. Fix: tune on more data with a safety margin, confirm on an untouched set.
- Finer threshold search: only ~1-2 ms gain over the coarse search.
- **Model switching costs time** on the Mac (s runs ~27% slower right after another model). The cost model ignores this. Batching photos avoids it; video can't, and the Pi may behave differently, so measure it there.
- Clean-up: cross-class NMS raises precision (0.723 -> 0.754) but lowers mAP (0.504 -> 0.488); an option for counting-type uses only. Per-class thresholds made F1 worse (too little data per class). Neither enabled.
- `shrink_once`: ~0-2 ms on the Mac (within noise), so off there; on in `pi.yaml`, to be measured on the Pi's slower CPU.
- An n-first router overfits (passed tuning, failed test). s-first wins on the Mac because s costs only ~11 ms more than n. Re-check on the Pi.
- The router helps in the s-to-m accuracy range; above m, plain l/x beats it. All costs are Mac costs.

### Pi 5 + AI HAT+ 13 TOPS (Hailo-8L): measured 2026-12-13
Models compiled on a Windows desktop (WSL2 Ubuntu 22.04, Hailo DFC 3.34, CPU only): n 1.2 h with 1,024 calibration images; l 6.4 h with 512 (1,024 ran out of 16 GB RAM); m not compiled yet. Pi runs HailoRT 4.23 (`sudo apt install hailo-all`). Full report for all platforms: `docs/results/compare_all_platforms.md`.

| bench500 | Mac mAP | Hailo mAP | Hailo ms/photo |
|---|---|---|---|
| n | 0.433 | 0.412 | 34 (29.5 FPS) |
| s | 0.498 | 0.477 | 47 (21 FPS) |
| l | 0.567 | 0.530 | 93 (11 FPS) |
| router s→l (16% escalated) | | 0.498 | 61.5 |

- INT8 costs ~0.02 mAP for n/s and 0.037 for l. Confidences drop (s by ~0.07 on average), so thresholds need re-tuning on the Pi.
- Router: 33% cheaper than always-l for -0.032 mAP; +0.012 over a random s/l mix at the same rate (95% -0.001 to +0.023, not clear). At 40% escalation: 0.517 at ~84 ms vs random 0.496.
- 30 FPS is out of reach on the 8L even for n (the 8L splits each model into 5-8 "contexts" swapped per frame). s holds 20.4 FPS for 15 min with 0 errors. Peak 38 °C (CPU runs: 60+ °C).
- Two processes can't open the chip at once (`HAILO_OUT_OF_PHYSICAL_DEVICES`); the router shares one connection inside one process, which works (s->l switch costs ~3 ms).

### Moving to the Raspberry Pi 5 + AI HAT (prepared 2026-11-30; Hailo-8L results above)
1. **Mac:** `python -m unittest tests.test_pi_ready` (fake chip), `python deploy/build_pi_kit.py`, `python deploy/fetch_calibration.py` (both write to `runs/pi_kit/`, gitignored: copy it by scp/USB).
2. **Lab PC (x86 Linux, Hailo DFC v5.x):** `bash deploy/lab_export.sh runs/pi_kit/calib s l m n`, then scp `models/` to the Pi.
3. **Pi:** install `hailo-h10-all` (see the header of `deploy/pi_setup.sh`), `bash deploy/pi_setup.sh`, then `python deploy/preflight.py`, then `python deploy/worth_it.py`.
4. Re-measure costs and accuracy and re-tune before trusting any threshold. Pi target is **30 FPS** (`configs/pi.yaml`); the Mac stays at 15.

`yolo_router/hailo_backend.py` runs s and l on one shared chip connection (Ultralytics' own backend opens one per model). Confidence bands are in `router.bands`. `video.py --source picam` or a USB camera number reads a camera.

**CORRECTION (2026-11-30), about the OLD mid_low score:** At equal cost, a random mix of s and m does about as well: the router is +0.005 mAP on the COCO holdout (95% range -0.002 to +0.012) and -0.001 on VOC (-0.008 to +0.003), so neither difference is statistically clear. The 18% (COCO) and 31% (VOC) savings are only against always running m, and come mostly from accepting slightly lower accuracy. Video: 0.715 was the best of 228 settings on the same 3 clips; replaying it with other timings gave 0.677 to 0.700 (always-s 0.677), so the gain over always-s, and the +0.011 from tracking, may be noise. `final_check.py` now reports the random-mix comparison.

### Demo app (local web page): `app.py`
A Gradio web app with four tabs: **How it works** (plain-language pipeline explanation with flowcharts, for the professor), **Photo** (upload or pick an example; router or any single model; shows what s saw, the uncertainty score and the decision, the final boxes and a table), **Video** (router or single model on a clip, up to 15 s; annotated video, % frames where l ran, ms/frame, lag, a time-per-frame chart), **Results** (scorecards and plots). Runs locally only; not on the internet.
```bash
python app.py
```
Then open http://127.0.0.1:7860.

**Sharing with the professor and teammate (current setup, 2026-11-14):** a temporary, password-protected public link served from this Mac:
```bash
SHARE=1 python app.py
```
It prints a `https://....gradio.live` link (valid up to 1 week, **only while the Mac is on and the app is running**; a new link each restart, so resend it). Logins are read from `.demo_auth` (one `username:password` per line, gitignored, chmod 600). Without a login the link returns 401.
**Hugging Face Spaces:** Gradio Spaces now need a PRO subscription (402 Payment Required on create, 2026-11-14), so it isn't hosted there. `configs/hf.yaml` (CPU, Mac-equivalent timing) and `deploy/build_space.py` (builds a 25.6 MB Space with Pexels-only examples) are ready if PRO is ever bought; the CPU build was tested locally.

### Test on unseen, non-COCO images: Pascal VOC 2007 (2026-11-14)
4,952 photos / 12,032 objects from a different source (Oxford, 2007), never seen by the COCO-trained models; all 20 VOC classes map to COCO classes ("difficult" objects excluded). Data: `~/datasets/voc2007/VOCdevkit/VOC2007` (438 MB zip from Ultralytics' GitHub mirror).
```bash
python evaluate_models.py --dataset voc07 --n-images 0
```
```bash
python final_check.py --eval runs/eval/voc07_4952_seed0.pkl
```
| VOC 2007 test | mAP50-95 | mAP50 | Real ms |
|---|---|---|---|
| n | 0.626 | 0.813 | 27.7 |
| s | 0.689 | 0.861 | 36.9 |
| m | 0.709 | 0.873 | 83.4 |
| l | 0.717 | 0.875 | 107.1 |
| x | 0.727 | 0.881 | 185.7 |

- **The COCO-tuned photo router transfers unchanged:** *(see CORRECTION 2026-11-30: savings are vs always-m / tuned-on-clip best)* 0.695 vs always-m 0.709 (−0.014, bootstrap 95% −0.018 to −0.009, inside target in 99%), **31% cheaper** (55.6 vs 80.6 ms), escalates 18%. Real clock on 400 VOC images: router 61.2 ms one-at-a-time (−33%), 68.0 batched (−26%) vs always-m 91.8.
- **Re-tuning on VOC didn't beat it:** tuned on half A, tested on half B: 0.694 @ 58.2 ms vs the COCO-tuned 0.693 @ 55.2 ms.
- **But VOC is easy:** the s-to-m gap is only 0.020, so always-s (0.689) sits exactly on the target. Here the router mostly adds a safety margin (+0.006 over s), not savings over s. The router's value depends on how hard the data is.
- **Pseudo-labels hold on VOC too:** ranking agreement 0.989.
- Whole-program check: every script ran. Fixed: `detect.py` now accepts short model names (`--model s`); `benchmark.py` warms up on real images (small samples had reported ~8x the true cost because the Mac GPU re-initialises for each new image size).

### Video router (step 4)
`yolo_router/video_router.py` + `tracking.py`: **s on every frame**; **l** runs on a frame when s looks unsure (mid_low >= 8) or l hasn't run for 10 frames, **and** the 15 FPS time credit covers it (each frame earns 66.7 ms and pays its real cost). A simple IoU tracker carries l's labels onto the tracked objects for 10 frames. Settings: `video_router:` in the config.
```bash
python cache_video.py --source videos/cluttered.mp4
```
```bash
python tune_video.py --clips runs/eval/video_simple.pkl runs/eval/video_cluttered.pkl runs/eval/video_lab_trial.pkl
```
```bash
python video.py --source videos/cluttered.mp4 --router
```
**Result (2026-11-14, 3 clips, 1,574 frames, scored against x):** *(see CORRECTION 2026-11-30: savings are vs always-m / tuned-on-clip best)* router agreement 0.715 vs always-s 0.677 and always-l 0.736 (closes ~2/3 of the s-to-l gap), mean 43.8 ms/frame, max lag 133 ms, l on 11% of frames. Tracking adds +0.011. Leave-one-clip-out: better than always-s on 2 clips (+0.025, +0.011), a tie on the third (-0.004). **Live** on cluttered.mp4: 42.6 ms/frame (23.5 FPS), l on 11%, max lag 151 ms. Caveats: only 3 clips; pseudo-label gaps are stretched ~2x; "always-m" scored below s against x here, a sign that clip-level pseudo scores are rough.

### Scoring without labels (pseudo-labels)
`--pseudo x:0.5` in `final_check.py` / `tune_router.py` treats x's confident boxes as the answers. `validate_pseudo.py` checks it on COCO: ranks 28 models/policies like real labels (Spearman 0.996), but gaps are ~2-2.5x larger. Rules: never escalate to the reference model (it agrees with itself; `tune_router.py` now excludes it), and use a tolerance of ~0.04-0.05 against x for a real 0.02.

### Router v2 (learned score): tried, not adopted
`train_router_v2.py`: a ridge model on 20 cheap features of s's output, 5-fold out-of-fold threshold tuning. Predicting per-image gain (corr 0.36) or yes/no "l helps" both cost ~73 ms vs v1's 66 ms at the same target on 3,000 images, so v1 stays. Saved model: `configs/learned_score_mac.json` (unused).

### Why our mAP reads ~0.01 below `yolo val`
Ultralytics' own val gives 0.487 (rect padding) vs 0.477 (square padding) for n on coco128; our single-image harness gives 0.471. It's an image-padding difference, not a bug.

### Check the setup still works: `smoke_test.py`
Runs yolo26n on the bus photo. It should find 1 bus and 4 people, and it saves `bus_annotated.jpg`.
```bash
python smoke_test.py
```

### Score a model's accuracy on coco128: `yolo val`
Prints precision, recall and mAP (the "all" row is the summary). Change `yolo26n` to s / m / l / x.
```bash
yolo val model=yolo26n.pt data=coco128.yaml device=mps
```

### Ultralytics' own predict command (same as detect.py, without the printout)
```bash
yolo predict model=yolo26n.pt source=trialpers/ device=mps save=True
```
Paths with `~` don't work after `=`. Use `$HOME` instead, e.g. `source=$HOME/datasets/coco128/images/train2017`.

### Where results go
Each run makes a new folder in `runs/detect/` (`predict`, `predict-2`, …, `val`, `val-2`, …). The terminal's last line says which. Open them all with:
```bash
open runs/detect
```

### Live webcam
Press `q` in the window to stop.
```bash
yolo predict model=yolo26n.pt source=0 device=mps show=True
```

### In VS Code
Open the `yolo-router` folder, open `detect.py`, and click ▶ (top right). If a VS Code terminal doesn't show `(.venv)`, run the "Always first" command above.

## Environment (set up 2026-10-25)
- Machine: M1 MacBook. Default system Python is 3.14.5 (python.org installer); leave it alone.
- Project Python: 3.12.15 from Homebrew (`/opt/homebrew/bin/python3.12`). Chosen because ML libraries lag the newest Python. Homebrew 3.11.15 is also installed.
- Virtual environment: `.venv/` in this folder. Activate with `cd ~/yolo-router && source .venv/bin/activate`.
- Key packages: ultralytics 8.4.189, torch 2.14.1, torchvision 0.29.1. Everything is pinned in `requirements.txt`; rebuild with `pip install -r requirements.txt`.
- GPU: `torch.backends.mps.is_available()` is True. Use `device="mps"`.
- Ultralytics' global setting `datasets_dir` is `~/datasets` (fixed 2026-10-26; it had still pointed at the old Downloads path). Check with `yolo settings`. `coco128` lives in `~/datasets/coco128`.

## Files
- `smoke_test.py`: runs `yolo26n.pt` on Ultralytics' bus.jpg with MPS. Expected result: 1 bus (0.88) and 4 people (0.87, 0.86, 0.85, 0.65). Saves `bus_annotated.jpg`.
- `detect.py`: `python detect.py [--model yolo26n.pt] [--source path] [--conf 0.25] [--no-open]`. Prints every detection (class, confidence, pixel box), saves annotated images to `runs/detect/predict-N`, and opens them in Preview. Defaults: yolo26m on `trialpers/`.
- `.vscode/settings.json`: points VS Code at `.venv`. The global VS Code setting points at /usr/local/bin/python3 (3.14). VS Code's Python extension is the 2026 "Python Environments" version, where "Select Interpreter" is replaced by "Python: Set Project Environment". Terminals (in VS Code, this app or macOS Terminal) may not auto-activate, so `source .venv/bin/activate` is the reliable fix.
- `docs/`: `yolo-router_report.pdf` (project report) and `make_report.py`, which builds it (needs reportlab in a separate env; see the file header).
- `docs/router_pipeline.md` / `.docx`: how the router works, every parameter, measurement method, results and checks (Word version for sharing). Rebuild the Word file with `python docs/tools/charts.py` (flowcharts to `docs/figures/`) then `node docs/tools/md2docx.js` (needs the npm `docx` package on NODE_PATH).
- `.gitignore`: .venv, `__pycache__`, `*.pt`, `runs/`, `.DS_Store`, videos (`*.mp4`, `*.mov`, `*.avi`), `trialpers/`.
- Git repo on `main`, hosted on the public GitHub repo https://github.com/AshwinKuruvilla/BPDC-yolo (created 2026-11-07; GitHub CLI `gh` installed via Homebrew, logged in as AshwinKuruvilla). Push with `git push`. This repo has `http.postBuffer` set to 150 MB because pushes over 1 MB failed with HTTP 400. `trialpers/`, `videos/`, weights, `runs/` and datasets are gitignored.

## Plan / next steps
Done (see sections above): environment, early experiments, router foundation, evaluation harness, photo router v1 + optimisation pass, honest video timing, GitHub backup, report.

Done on the Mac (2026-11-14): scoring against x for unlabelled images, video router (step 4), learned router v2 (lost to v1), the ~0.01 gap vs `yolo val` (padding). Possible later: richer learned router, background-thread big model (option 3), ghost boxes for objects only the big model saw.
Needs hardware: compile `.hef` on the lab PC, write `HailoBackend`, re-benchmark and re-tune on the Pi.
Needs the professor: hardware availability, application and speed target, labelled domain data, success criterion.
