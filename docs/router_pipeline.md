# yolo-router: pipeline, parameters and checks

*State as of 2026-11-11. Every number below comes from `configs/mac.yaml`, the code in `yolo_router/`, or a measured run. All costs are **M1 Mac** costs; the Raspberry Pi 5 + AI HAT+ 2 will differ and must be re-measured.*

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
| Video (`video.py`) | one fixed model on every frame | — | boxes ≥ `--conf` (default 0.25) | **No video router yet** (step 4) |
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
| Simulated cost | **66.3 ms vs 80.6 ms → 18% cheaper** |
| Real clock, 400 images, batched | **69.8 ms vs 89.9 ms → 22% faster** |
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

---

## 10. Measuring when there are no known answers (planned)

On the professor's own images there may be no labelled boxes, so mAP can't be computed directly.

| Method | How | Trust | Use for |
|---|---|---|---|
| Hand-label a sample | 200–500 images; pre-draw with x, a person corrects (Label Studio / CVAT / Roboflow) | Highest | Final reported numbers |
| Agreement with x (pseudo-labels) | Treat x's confident boxes (e.g. ≥ 0.5) as the answers; score the router against them | Medium: measures closeness to x, can't see x's own mistakes | Re-tuning thresholds on new images, automatically |
| Human spot-check | Review a sample of outputs, count misses / wrong labels / duplicates | Qualitative | Sanity check after changes |
| Label-free monitoring | Escalation rate, score distribution, s-vs-l disagreement from `router.log` | Warning lights only | Watching the router on the Pi |
| Task metric | e.g. person count or alert accuracy vs a person's count | Depends on the task | If the application has a concrete goal |

---

## 11. Not built yet

| Item | Status |
|---|---|
| Video router (15 FPS budget, background escalation + tracking) | Next (step 4) |
| Learned uncertainty score (router v2) | Later |
| Hailo backend, `.hef` compilation, Pi benchmarks and re-tuning | Needs the hardware and the lab PC |
| Evaluation on the professor's domain images | Needs their data |
