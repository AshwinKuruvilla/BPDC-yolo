# yolo-router: pipeline, parameters and checks

*State as of 2026-11-30. Every number below comes from `configs/mac.yaml`, the code in `yolo_router/`, or a measured run. All costs are **M1 Mac** costs; the Raspberry Pi 5 + AI HAT+ 2 will differ and must be re-measured.*

---

## Important: how to read the savings (added 2026-11-30)

- **Current photo signal.** Photo score `rare_unsure` (2026-11-30): sum over s's boxes (conf >= 0.1) of class weight x c x (1 - c), where the class weight is 1/(how often the class appears in the 3,000 COCO tuning images). Escalate to l at >= 0.7397. COCO holdout: 0.5061 mAP at 59.2 ms, against a random s/m mix of the same cost +0.012 (95% +0.004 to +0.018), and against the old mid_low score at the same cost +0.006 (+0.002 to +0.011). Real clock, 300 holdout photos: 64.5 ms vs 78.4 ms for a random mix of about equal accuracy. Pascal VOC: no clear difference from random (-0.0004, -0.004 to +0.004). Tried and dropped: fusing s and l boxes (0.5402 vs l alone 0.5403), trees and ridge on box features, s's internal features (2,304 numbers), all no better than rare_unsure. The ceiling (true benefit known) is about +0.037 over random, so most headroom remains. Caveats: the weights suit mAP, which counts all 80 classes equally, and are COCO-specific; another application needs its own weights. The holdout has been looked at several times (never to choose this signal). The video router still uses mid_low. Sections 3 to 9 below describe the older mid_low score.
- **Photos, older mid_low score.** At equal cost, a random mix of s and m does about as well: the router is +0.005 mAP on the COCO holdout (95% range -0.002 to +0.012) and -0.001 on VOC (-0.008 to +0.003), so neither difference is statistically clear. The 18% (COCO) and 31% (VOC) savings are only against always running m, and come mostly from accepting slightly lower accuracy.
- **Video.** 0.715 was the best of 228 settings on the same 3 clips; replaying it with other timings gave 0.677 to 0.700 (always-s 0.677), so the gain over always-s, and the +0.011 from tracking, may be noise.
- **Pi target.** 30 FPS. Nothing has been run on the Pi yet.

---

## 1. The big picture

The router sits around YOLO. For each image it runs a cheap model, decides from that model's own output whether the answer is trustworthy, and only pays for a bigger model when it isn't.

```mermaid
flowchart LR
    A[Image] --> B[Router]
    B -->|easy| C[YOLO26-s only]
    B -->|hard| D[YOLO26-s, then YOLO26-l]
    C --> E[Boxes + labels + confidences]
    D --> E
    E --> F[Decision log]
```

Two phases use the same code:

| Phase | What happens | Where |
|---|---|---|
| **Live** | The router processes real images or frames | `yolo_router/router.py` (`route`, `route_batch`) |
| **Offline** | Every model is run once on labelled images; router rules are simulated and tuned from the saved results | `evaluate_models.py`, `tune_router.py`, `final_check.py` |

---

## 2. Fixed settings for every YOLO call

Every call goes through one function, `detect(image, model, conf)` in `yolo_router/backends.py`. It runs Ultralytics `model.predict(...)`, waits for the GPU to finish (`torch.mps.synchronize()`), and returns boxes, confidences, classes and the **real time taken**.

| Setting | Value | Meaning |
|---|---|---|
| `backend` | `ultralytics` | Runs `.pt` model files with PyTorch (the Pi will use `hailo` / `.hef`) |
| `device` | `mps` | Apple M1 GPU |
| `imgsz` | `640` | Every image is resized so its long side is 640 px before YOLO sees it |
| `iou` | `0.7` | YOLO's built-in duplicate removal (NMS): drops a box that overlaps a more confident box **of the same class** by more than 70% |
| `conf` | `0.25` | Default confidence cut-off for boxes the router **returns** |
| Timing | wall clock incl. pre/post-processing | Waits for the GPU, so the time is honest (Ultralytics' own timer under-reports on MPS) |
| Model loading | once, then kept in memory | `warmup()` loads and runs each model once so loading time never lands on a real image |

### Models and their measured cost

Cost = median real time per image over 100 COCO images × 2 runs (`benchmark.py --limit 100 --reps 2`). mAP is from the untouched 2,000-image holdout set.

| Model | File | Cost (ms/image) | Holdout mAP50-95 | Used by the router? |
|---|---|---|---|---|
| n | `yolo26n.pt` | 26.0 | 0.393 | No |
| s | `yolo26s.pt` | 36.9 | 0.472 | **Yes: first model** |
| m | `yolo26m.pt` | 80.6 | 0.517 | No (the **reference** the router is compared with) |
| l | `yolo26l.pt` | 103.8 | 0.535 | **Yes: escalation model** |
| x | `yolo26x.pt` | 185.0 | 0.561 | No |

---

## 3. The live path for one photo: `route(image)`

### Flowchart

```mermaid
flowchart TD
    IN[Input image] --> SH{shrink_once?<br/>currently OFF on Mac}
    SH -->|on| RS[Resize once: long side 640<br/>remember scale factor]
    SH -->|off| S1
    RS --> S1
    S1["Step 1: detect(image, 's', conf=0.1)<br/>~36.9 ms"] --> F["Step 2: count warning signs<br/>n_sure (>=0.5), n_mid (0.25-0.5), n_low (0.1-0.25)<br/>n_small, n_cross (logged only)"]
    F --> SC["Step 3: score = mid_low = n_mid + 0.5 x n_low"]
    SC --> D{"Step 4: score >= 5.5?"}
    D -->|"No (about 72% of images)"| K["Keep s's boxes with conf >= 0.25<br/>total ~36.9 ms"]
    D -->|"Yes (about 28% of images)"| L["detect(image, 'l', conf=0.25)<br/>discard s's boxes<br/>total ~36.9 + 103.8 = ~140.7 ms"]
    K --> CL{"Optional clean-up<br/>cross-class NMS: OFF by default"}
    L --> CL
    CL --> RB{"Image was resized?"}
    RB -->|yes| SCALE[Scale boxes back to original size]
    RB -->|no| OUT
    SCALE --> OUT["Step 5: return boxes<br/>+ score, decision, time in dets.extra<br/>+ one row in router.log"]
```

### Plain-text version

```
image
  │
  ├─(shrink_once on?)── resize once to 640 long side (OFF on the Mac)
  │
  ▼
STEP 1  run s, conf 0.1                                  ~36.9 ms
  │     (low cut-off on purpose: weak guesses are the evidence of uncertainty)
  ▼
STEP 2  count s's boxes:  sure ≥0.5 │ mid 0.25–0.5 │ low 0.1–0.25
  ▼
STEP 3  score = n_mid + 0.5 × n_low          ("mid_low")
  ▼
STEP 4  score ≥ 5.5 ?
  ├── no  → keep s's boxes with conf ≥ 0.25              total ~36.9 ms
  └── yes → run l, conf 0.25, use l's boxes instead      total ~140.7 ms
  ▼
(optional cross-class duplicate removal: OFF)
  ▼
STEP 5  return boxes, log {score, escalated_to, ms, counts}
```

### Step-by-step parameters

| Step | What | Parameter | Value | Why |
|---|---|---|---|---|
| 1 | First model | `router.first` | `s` | On the Mac, s costs only ~11 ms more than n but is far more accurate, so fewer images need escalating. An n-first router overfit (passed tuning, failed test). |
| 1 | First-pass cut-off | (code) | `0.1` | The router needs s's weak guesses to judge uncertainty |
| 2 | "Sure" box | (code) | conf ≥ 0.5 | |
| 2 | "Middling" box | (code) | 0.25 ≤ conf < 0.5 | s saw something but isn't sure |
| 2 | "Weak" box | (code) | 0.1 ≤ conf < 0.25 | Faint guesses |
| 2 | Small box (logged) | `router.small_area` | box area < 0.003 × image area | About 32×32 px in a 640×480 image |
| 2 | Class conflict (logged) | `router.cross_iou` | overlap > 0.6, different classes | e.g. one corgi as "dog" + "cat" |
| 3 | Score | `router.score` | `mid_low` = n_mid + 0.5 × n_low | Chosen by tuning (section 6) |
| 4 | Escalation rule | `router.levels` | `{threshold: 5.5, model: l}` | Tuned on 3,000 images with a 0.005 safety margin |
| 4 | Escalated call | `conf` | `0.25` | |
| 4 | Output cut-off (not escalated) | `conf` | `0.25` | |
| — | Resize once | `router.shrink_once` | `false` (Mac) | Saves only ~0–2 ms on the Mac (within noise) |
| — | Clean-up | not wired in by default | off | See section 8 |

### Two real examples (holdout images)

| Image | s's boxes (conf ≥ 0.1) | Counts | Score | Decision | Cost |
|---|---|---|---|---|---|
| `000000000724.jpg` street with stop signs | stop sign 0.95, truck 0.38, truck 0.16 | sure 1, mid 1, low 1 | 1 + 0.5×1 = **1.5** | **keep s** | ~36.9 ms |
| `000000001296.jpg` people with phones | 12 boxes: person 0.94 … 0.11, cell phone 0.70 / 0.48 / 0.11 | sure 3, mid 5, low 4 | 5 + 0.5×4 = **7.0** | **escalate to l** | ~140.7 ms |

In the second image, l returned person 0.94, cell phone 0.87, person 0.59, cell phone 0.55, person 0.26: more confident on the phone (0.87 vs s's 0.70) and without s's spread of shaky "person" guesses.

---

## 4. The batch path for photos: `route_batch(images)`

The decisions are identical to `route()`; only the order of work changes. It exists because **switching between models costs time**: on the Mac, s took ~39 ms back-to-back but ~50 ms right after another model had run.

```mermaid
flowchart TD
    B[Batch of photos] --> P1["Pass 1: run s on EVERY photo (conf 0.1)"]
    P1 --> SC[Score each photo: mid_low]
    SC --> SPLIT{"score >= 5.5?"}
    SPLIT -->|no| KEEP["Keep s's boxes (conf >= 0.25)"]
    SPLIT -->|yes| QUEUE[Add to the l queue]
    QUEUE --> P2["Pass 2: run l once over all queued photos (conf 0.25)"]
    KEEP --> OUT[Results in original order + log]
    P2 --> OUT
```

| | Model switches | Real time per image (400 holdout images) |
|---|---|---|
| Always m | none | 89.9 ms |
| `route()` one at a time | after every escalation | 76.5 ms (15% saving, varies between runs) |
| `route_batch()` | one | **69.8 ms (22% saving, steady)** |

Video can't use batching, because each frame needs its answer immediately.

---

## 5. Settings per situation

| Situation | First call | Escalated call | Returned | Notes |
|---|---|---|---|---|
| Live router, one photo | s @ conf 0.1 | l @ conf 0.25 | boxes ≥ 0.25 | `route()` |
| Live router, batch of photos | s @ conf 0.1 (all) | l @ conf 0.25 (queued) | boxes ≥ 0.25 | `route_batch()` |
| Accuracy measurement (mAP) | every model @ conf **0.001** | — | all boxes | mAP needs even weak boxes, as `yolo val` does |
| Router simulation | cached s @ 0.001, features from boxes ≥ 0.1 | cached l @ 0.001 | — | Same `features()`/`score()` code as live |
| Video router (`video.py --router`) | s @ conf 0.1 every frame | l @ `--conf`, when score ≥ 8 or 10 frames since l, and the time credit allows | boxes ≥ `--conf`; l's labels carried on tracked objects for 10 frames | Section 10 |
| Video, single model (`video.py`) | one fixed model on every frame | — | boxes ≥ `--conf` (default 0.25) | Timing tool |
| Raspberry Pi (`configs/pi.yaml`, not yet run) | `.hef` s @ conf 0.1 | `.hef` l | boxes ≥ **0.20** | Quantised models give lower confidences; `shrink_once: true`; costs and threshold to be re-tuned |

### Mac vs Pi configuration

| Key | `mac.yaml` | `pi.yaml` |
|---|---|---|
| `backend` | `ultralytics` | `hailo` (placeholder backend) |
| models | `yolo26{n,s,m,l,x}.pt` | `models/yolo26{n,s,m,l,x}.hef` (l, x unverified on Hailo-10H) |
| `conf` | 0.25 | 0.20 |
| `costs_ms` | n 26.0, s 36.9, m 80.6, l 103.8, x 185.0 | empty: measure on the Pi |
| `router.first` | s | s (re-check: n may win on the Hailo) |
| `router.levels` | 5.5 → l | 5.5 → l (Mac placeholder, re-tune) |
| `router.shrink_once` | false | true (to be measured) |
| `profiles.photo` | reference m, max drop 0.02 | same |
| `profiles.video` | 15 FPS | same |

---

## 6. How the router was tuned (offline)

### Pipeline

```mermaid
flowchart TD
    COCO["COCO val2017: 5,000 labelled images<br/>~/datasets/coco"] --> SPLIT["Split into 4 disjoint sets<br/>(zero shared images)"]
    SPLIT --> T1[Tuning 500]
    SPLIT --> T2[Test 500]
    SPLIT --> T3[Final 2,000]
    SPLIT --> HO["Holdout 2,000<br/>(untouched until the end)"]
    T1 & T2 & T3 & HO --> EV["evaluate_models.py<br/>run n, s, m, l, x on every image at conf 0.001<br/>cache all boxes + real ms in runs/eval/*.pkl"]
    EV --> TUNE["tune_router.py on Tuning + Test + Final (3,000 images)<br/>simulate ~2,010 rules: 5 scores x thresholds x escalation models"]
    TUNE --> PICK["Pick the CHEAPEST rule with<br/>mAP >= (always-m mAP - 0.02) + 0.005 margin"]
    PICK --> LOCK["Write it to configs/mac.yaml<br/>(locked BEFORE the holdout check)"]
    LOCK --> FC["final_check.py on the Holdout, once<br/>mAP, cost, bootstrap error bar"]
    FC --> LIVE["Real-clock checks<br/>live router vs always-m"]
```

### Data splits

| Set | Cache file | Images | Labelled objects | Used for |
|---|---|---|---|---|
| Tuning | `runs/eval/coco_500_seed0.pkl` | 500 | 3,778 | Tuning (first round and final) |
| Test | `runs/eval/coco_500_seed1_test.pkl` | 500 | 3,558 | First check, later tuning |
| Final | `runs/eval/coco_2000_seed2_final.pkl` | 2,000 | 14,514 | Second check, later tuning, clean-up experiments |
| **Holdout** | `runs/eval/coco_2000_seed3_holdout.pkl` | 2,000 | 14,485 | **One final check only** |

### Tuning parameters

| Parameter | Value |
|---|---|
| Candidate scores | `mid` (n_mid), `mid_low` (n_mid + 0.5·n_low), `unsure_frac` ((n_mid+n_low)/(n_sure+n_mid+n_low+1)), `small` (n_small), `combined` (n_mid + 0.5·n_low + 0.5·n_small + 2·n_cross) |
| First model | s (n also tried: overfit) |
| Escalation models | every model bigger than the first (m, l, x) |
| Single-level thresholds | every distinct score value (capped at ~200 via 0.5% percentile steps) |
| Two-level thresholds | pairs at 5% percentile steps, with pairs of escalation models |
| Rules simulated | ~2,010 |
| Simulated cost of an image | cost(s) + cost(escalation model) if escalated, else cost(s) |
| Target | always-m mAP50-95 on the same images − 0.02 |
| Safety margin | +0.005 (added after a margin-free rule missed the target on new images) |
| Selection | cheapest rule that meets target + margin |
| Winner | `mid_low ≥ 5.5 → l`: 0.509 mAP at 66.0 ms on the 3,000 images (always-m 0.523 at 80.6 ms) |

---

## 7. How effectiveness is measured

### Accuracy: mAP50-95 (`yolo_router/evaluate.py`)

| Parameter | Value |
|---|---|
| Ground truth | COCO `instances_val2017.json`; 80 classes; "crowd" boxes skipped |
| Prediction cut-off | conf 0.001 |
| A box is correct if | same class as a true box **and** overlap (IoU) ≥ threshold |
| IoU thresholds | 10 levels: 0.50, 0.55 … 0.95 (averaged → mAP50-95; 0.50 alone → mAP50) |
| Matching | greedy, most confident first; each true box can be claimed once (same rule as Ultralytics) |
| AP calculation | Ultralytics' `ap_per_class` |

### Cost

| Measure | How |
|---|---|
| Per-model cost | Median real ms per image (`benchmark.py`), stored in `costs_ms` |
| Router cost (simulated) | Average over images of cost(s) + [escalated] × cost(l) |
| Router cost (real) | Wall clock around `route()` / `route_batch()` on real images |

### Statistical confidence

| Parameter | Value |
|---|---|
| Method | Paired bootstrap: resample the evaluation images with replacement, recompute router mAP − always-m mAP |
| Resamples | 300 |
| Reported | Mean difference, 95% range, % of resamples inside the 0.02 target |

### Output quality (used for the clean-up tests)

| Measure | Definition |
|---|---|
| Precision | correct returned boxes ÷ all returned boxes (IoU ≥ 0.5) |
| Recall | correct returned boxes ÷ all true objects |
| F1 | 2·P·R / (P + R) |
| Applied to | the boxes the router actually returns (conf ≥ 0.25), not the 0.001 list mAP uses |

---

## 8. Results

### Baselines (mAP50-95 per set)

| Model | Cost (ms) | Tuning (500) | Test (500) | Final (2,000) | Holdout (2,000) |
|---|---|---|---|---|---|
| n | 26.0 | 0.406 | 0.446 | 0.407 | 0.393 |
| s | 36.9 | 0.462 | 0.519 | 0.478 | 0.472 |
| m | 80.6 | 0.531 | 0.559 | 0.527 | 0.517 |
| l | 103.8 | 0.541 | 0.580 | 0.544 | 0.535 |
| x | 185.0 | 0.566 | 0.601 | 0.571 | 0.561 |

Sets differ in difficulty (the 500-image test set is easier), so comparisons are only made within a set.

### Router (reportable: holdout)

| | Value |
|---|---|
| Router mAP50-95 | **0.507** |
| Always-m mAP50-95 | 0.517 |
| Difference | **−0.010** (bootstrap 95%: −0.017 to −0.005; inside the 0.02 target in 100% of resamples) |
| Target | 0.497 ✓ |
| Images escalated to l | 567 / 2,000 (28%) |
| Simulated cost | **66.3 ms vs 80.6 ms → 18% cheaper than always-m** (not clearly better than a random s/m mix of the same cost) |
| Real clock, 400 images, batched | **69.8 ms vs 89.9 ms → 22% faster than always-m** |
| Real clock, 400 images, one at a time | 76.5 ms → 15% (varies between runs) |

### How the result was reached

| Stage | Rule | Result | Lesson |
|---|---|---|---|
| Tune 500 / test 500 | n first | passed tuning, **failed** test (0.530 < 0.539) | Overfit; s first is better on the Mac |
| Tune 500 / test 500 | s, mid_low ≥ 5.65 → l | test 0.560 vs m 0.559, 20% cheaper | Looked like a tie with m… |
| Fine search on 500 | s, combined ≥ 7.5 → l | final 2,000: **0.504, missed** target 0.507 | …small sets and a threshold at the target line were optimistic |
| Tune 3,000 + 0.005 margin | **s, mid_low ≥ 5.5 → l** | holdout: **0.507, met** target 0.497 | Final, reportable |

### Clean-up experiments (router output, final 2,000-image set)

| Variant | mAP50-95 | Precision | Recall | F1 | Boxes | Decision |
|---|---|---|---|---|---|---|
| Router as is | **0.504** | 0.723 | **0.651** | 0.685 | 13,068 | **Default** |
| + cross-class NMS 0.7 | 0.499 | 0.729 | 0.647 | 0.686 | 12,873 | |
| + cross-class NMS 0.5 | 0.488 | **0.754** | 0.639 | **0.692** | 12,303 | Option for counting-type uses |
| + per-class thresholds | 0.504 | 0.720 | 0.636 | 0.675 | 12,823 | Rejected (learned on 500 images, didn't transfer) |
| + both | 0.499 | 0.725 | 0.632 | 0.676 | 12,646 | Rejected |

Cross-class NMS parameters: overlap threshold 0.7 or 0.5, keeps the most confident box regardless of class. Per-class thresholds: candidates 0.10–0.70 in 0.05 steps, chosen per class to maximise F1, only for classes with ≥ 30 labelled objects (otherwise 0.25).

### Other optimisation findings

| Item | Finding | Decision |
|---|---|---|
| Finer threshold search | ~1–2 ms gain over the coarse search | Kept (with the safety margin) |
| `shrink_once` (resize big images once) | ~2 ms per 4K resize; ~0–2 ms saved per escalated image, within noise; boxes unchanged (photos 9/10, video frames 40/40, COCO 40/40) | Off on the Mac; on in the Pi config, to be measured |
| Model switching | s: ~39 ms back-to-back, ~50 ms right after another model; l and m barely affected | `route_batch()` for photos; must be budgeted for video and measured on the Hailo |
| Where the router helps | Between s and m accuracy; above m, plain l or x beats it | Matches the current target |

---

## 9. Checks performed

| # | Check | Result |
|---|---|---|
| 1 | Smoke test (yolo26n on bus.jpg) | 1 bus + 4 people, as expected |
| 2 | Hand verification of n / m / x on 10 trial photos | Every box checked against its coordinates; findings recorded |
| 3 | Reported vs real video timing | Ultralytics reported x ~20 ms/frame; real ~155 ms. Fixed in `video.py` |
| 4 | `detect()` interface vs earlier direct Ultralytics calls | Identical detections (statue: n horse 0.81; m dog 0.64 + horse 0.26) |
| 5 | Our mAP scorer vs `yolo val` on coco128 | n 0.471 vs 0.485, m 0.609 vs 0.617: consistently ~0.01 lower, same gaps between models |
| 6 | COCO download integrity | Both zips passed `unzip -t`; 5,000 images extracted |
| 7 | Data splits disjoint | 0 shared images across tuning / test / final / holdout; together they cover all 5,000 |
| 8 | Live router vs simulation | Same decision on 30/30 images |
| 9 | `route_batch()` vs `route()` | Same decisions 60/60, same boxes 60/60 |
| 10 | Policy locked before the holdout check | Yes: config written before `final_check.py` ran |
| 11 | Bootstrap on holdout | −0.010, 95% [−0.017, −0.005], 100% inside target |
| 12 | Real clock vs cost model | Batched router 69.8 ms vs cost-model 66.7 ms for the same escalation rate |
| 13 | Clean-up re-checked on a second, larger set | Same conclusions on the 500 test set and the 2,000 final set |
| 14 | `shrink_once` timing | First (noisy) test suggested 39%; careful interleaved test showed ~0–2 ms. Noise identified and rejected |
| 15 | Backup | Private GitHub repo `AshwinKuruvilla/BPDC-yolo` matches local (files and commits) |
| 16 | Pseudo-labels vs real labels (holdout, 28 policies) | Same ranking: Spearman 0.996, Pearson 0.997; gaps stretched ~2–2.5x |
| 17 | Router tuned against x, checked with real labels | x allowed: 0.499 (just inside target, 58% of resamples). x excluded: 0.517 (= m) but only 3% cheaper |
| 18 | Router v2 vs v1 at the same target (3,000 images, out-of-fold) | v2 73.2 / 73.8 ms vs v1 66.0 ms → v1 kept |
| 19 | `yolo val` padding modes vs our harness (coco128, n) | rect 0.487, square 0.477, ours 0.471 → padding difference |
| 20 | Video router: simulation vs live (cluttered.mp4) | Mean 43.8 vs 42.6 ms/frame; l on 11% vs 11%; max lag 133 vs 151 ms |
| 21 | Video router leave-one-clip-out | Beats always-s on 2 of 3 held-out clips (+0.025, +0.011), ties on the third (−0.004) |
| 22 | Router vs random s/m mix of equal cost | COCO +0.005 [−0.002, +0.012], VOC −0.001 [−0.008, +0.003]: not distinguishable |
| 23 | Hailo backend against a fake one-connection chip | 8/8 tests pass; not yet run on hardware |

---

## 10. The video router (`video.py --router`)

```mermaid
flowchart TD
    F[New frame] --> S1["Run s on the frame (conf 0.1)<br/>~33 ms"]
    S1 --> CR["Time credit += 66.7 ms budget - time spent"]
    CR --> SC["Uncertainty score (mid_low)"]
    SC --> W{"score >= 8<br/>OR l not run for 10 frames?"}
    W -->|no| TR
    W -->|yes| C{"Credit covers l (~92 ms)?"}
    C -->|no| TR["Update tracks with s's boxes<br/>replace labels with l's if l saw<br/>this object in the last 10 frames"]
    C -->|yes| L["Run l on the frame (~92 ms)<br/>credit -= cost; store l's labels on tracks"]
    TR --> OUT["Output boxes + log (time, lag, big?)"]
    L --> OUT
```

| Parameter (`video_router:`) | Value | Meaning |
|---|---|---|
| `fast` | s | Model on every frame |
| `big` | l | Model run when needed and affordable |
| `score` / `trigger` | mid_low / 8 | Run l when s's uncertainty score ≥ 8 |
| `refresh_frames` | 10 | …or when l hasn't run for 10 frames |
| `carry_frames` | 10 | Reuse l's label on a tracked object for 10 frames |
| Budget | 66.7 ms/frame (15 FPS) | From `profiles.video.target_fps` |
| Time credit | earns 66.7 ms per frame, pays real time spent; capped at l's cost | Keeps the average within budget and the lag bounded |
| `track_conf` / `match_iou` / `max_missing` | 0.25 / 0.3 / 10 | Boxes used for tracking / overlap to continue a track / frames before a track is dropped |

**Tuning:** every model cached on every frame of 3 clips (1,574 frames; `cache_video.py`); 228 settings replayed through the real router code (`tune_video.py`), scored against x (conf ≥ 0.5); "real-time" = mean ≤ 66.7 ms and max lag ≤ 300 ms.

| All 3 clips, against x | Agreement | Mean ms/frame | Max lag | Real-time |
|---|---|---|---|---|
| Always s | 0.677 | 33.9 | 0 ms | yes |
| Always l | 0.736 | 91.9 | 23 s | no |
| **Video router** (best of 228 settings; 0.677–0.700 in replays with other timings) | **0.715** | **43.8** | **133 ms** | **yes** (l on 11% of frames) |
| Router without tracking (`carry 0`) | 0.704 | 43.8 | 133 ms | yes |
| **Live, cluttered.mp4, real clock** | — | **42.6** | **151 ms** | **yes** (l on 11%) |

Leave-one-clip-out: +0.025 (office), +0.011 (film set), −0.004 (iPhone clip) vs always-s. Caveats: only 3 clips; agreement with x stretches gaps ~2x; always-m scored below s against x on these clips, so clip-level scores are rough.

---

## 11. Measuring when there are no known answers

| Method | How | Trust | Status |
|---|---|---|---|
| Hand-label a sample | 200–500 images; pre-draw with x, a person corrects | Highest | Planned (needs domain images) |
| **Agreement with x (pseudo-labels)** | x's boxes with conf ≥ 0.5 as the answers (`--pseudo x:0.5`) | Ranks like real labels (0.996) but gaps ~2–2.5x larger | **Built and validated**; used for the video router |
| Human spot-check | Review a sample of outputs | Qualitative | Ongoing |
| Label-free monitoring | Escalation rate, score distribution from the logs | Warning lights | Logs exist |

Rules learned on COCO: never escalate to the reference model when tuning against it (it agrees with itself), and use a tolerance of ~0.04–0.05 against x for a real 0.02. With x excluded but the plain 0.02, the router came out safe (real mAP = m) but only 3% cheaper.

## 12. Router v2 (learned score): tried, not adopted

| Version | Target learned | Out-of-fold correlation | Cost at the same accuracy target |
|---|---|---|---|
| v1 (hand-made: n_mid + 0.5·n_low) | — | — | **66.0 ms** |
| v2 ridge, 20 features | boxes gained per image | 0.36 | 73.2 ms |
| v2 ridge, 20 features | does l help? (yes/no) | 0.31 | 73.8 ms |

Both learned models found n_mid (middling boxes) the strongest signal, which is what v1 already uses.

## 13. Remaining work

| Item | Status |
|---|---|
| Hailo backend, `.hef` compilation, Pi benchmarks and re-tuning (photo and video) | Needs the hardware and the lab PC |
| Evaluation on the professor's domain images | Needs their data (or hand-labelling) |
| Big model in a background thread (video option 3) | Depends on whether the Hailo-10H can run two models at once |
| Richer learned router | Optional; linear v2 didn't beat v1 |
