# Metrics plan: Mac → Pi CPU → Pi + Hailo-8L

Every metric that could matter for the router project, so the same set can be measured on all three platforms and compared.
Nothing here is measured yet unless marked **(have)**. Cut down later for the final report.

Platform columns: **Mac** = M1 GPU (MPS) · **CPU** = Pi 5 CPU only · **Hailo** = Pi 5 + AI HAT+ 13 TOPS (Hailo-8L).
✓ = can measure · ~ = possible with extra tool/permission · — = not applicable.

## Ground rules (so the three platforms are comparable)
- Same image sets, same order, same `imgsz` 640, same `conf`/`iou`, same weights (`.pt` → `.hef` for Hailo).
- Fixed protocol: warm-up images discarded, N reps, report median and spread.
- Record conditions every run: date, software versions, power source (Mac plugged in, Low Power Mode off), room/chip temperature, background load.
- Image sets: COCO holdout (2,000, labelled), VOC 2007 (4,952, labelled), the 50-image Pi reference set, your 10 trial photos, the 3 video clips.
  The Pi CPU is ~10–30× slower, so it may need a fixed subset (e.g. 500 COCO images) that the Mac also reports separately.

---

## A. Detection accuracy (per model n/s/m/l/x and per router policy)
| # | Metric | What it tells us | Mac | CPU | Hailo |
|---|---|---|---|---|---|
| A1 | mAP50-95 **(have)** | Overall quality: right objects + tight boxes | ✓ | ✓ | ✓ |
| A2 | mAP50 **(have, VOC)** | "Found it at all" | ✓ | ✓ | ✓ |
| A3 | mAP75 | Strict box placement | ✓ | ✓ | ✓ |
| A4 | AP small / medium / large (COCO size buckets) | Where models fail: tiny objects? (tiling motivation) | ✓ | ✓ | ✓ |
| A5 | AR@1, AR@10, AR@100, AR by size | Best-case recall; how many objects can ever be found | ✓ | ✓ | ✓ |
| A6 | Precision / recall / F1 at the working threshold (0.25; 0.20 on Hailo) | What a user actually sees | ✓ | ✓ | ✓ |
| A7 | Per-class AP (80 classes), best and worst 10 | Which classes are weak; ties to `rare_unsure` weights | ✓ | ✓ | ✓ |
| A8 | Precision–recall curves; confidence sweep; best-F1 threshold | Where to set `conf` per platform (INT8 shifts it) | ✓ | ✓ | ✓ |
| A9 | False positives / image, missed objects / image | Error types in plain numbers | ✓ | ✓ | ✓ |
| A10 | Duplicate-box rate (same object boxed twice) | Seen on trial photos; NMS quality | ✓ | ✓ | ✓ |
| A11 | Wrong-class rate + confusion matrix | e.g. statue → "horse" | ✓ | ✓ | ✓ |
| A12 | Mean IoU of correct boxes | Box tightness alone | ✓ | ✓ | ✓ |
| A13 | Calibration: ECE + reliability diagram | Does "0.8 confident" mean right 80% of the time? The router's score relies on this | ✓ | ✓ | ✓ |
| A14 | Counting error per class per image | For counting-type applications | ✓ | ✓ | ✓ |
| A15 | Per-image AP distribution | Easy vs hard images; how many images the router could help | ✓ | ✓ | ✓ |
| A16 | Cross-dataset: COCO vs VOC **(have)** | Generalisation to unseen sources | ✓ | ✓ | ✓ |
| A17 | Robustness: blur, low light, noise, JPEG, downscaling (accuracy drop per level) | Real camera conditions | ✓ | ✓ | ✓ |
| A18 | Pseudo-label agreement vs x **(have)** | Scoring without labels (video, own photos) | ✓ | ✓ | ✓ |
| A19 | Trial-photo results by eye **(have)** | Sanity check, demo examples | ✓ | ✓ | ✓ |

## B. Cross-platform consistency (key for comparing Mac → Pi → Hailo)
| # | Metric | What it tells us | Mac | CPU | Hailo |
|---|---|---|---|---|---|
| B1 | Box match rate vs Mac (same image, IoU ≥ 0.5, same class) | Does the Pi see the same things? | ref | ✓ | ✓ |
| B2 | Confidence shift vs Mac (mean, distribution) | INT8 quantisation effect; how much to lower `conf` | ref | ✓ | ✓ |
| B3 | mAP drop vs Mac (FP32 → INT8) overall and per class | Price of the Hailo | ref | ✓ | ✓ |
| B4 | Router decision agreement vs Mac (% same escalate/accept) | Whether thresholds transfer or need re-tuning | ref | ✓ | ✓ |
| B5 | Determinism: same input twice → identical output | Reproducibility | ✓ | ✓ | ✓ |

## C. Router quality
| # | Metric | What it tells us | Mac | CPU | Hailo |
|---|---|---|---|---|---|
| C1 | Escalation rate **(have)** | How often the big model runs | ✓ | ✓ | ✓ |
| C2 | Accuracy–cost curve (Pareto front) for models, router, random mix, oracle | The whole trade-off in one picture | ✓ | ✓ | ✓ |
| C3 | Gain over cost-matched random mix + 95% CI **(have)** | The fair test: does the signal beat chance? | ✓ | ✓ | ✓ |
| C4 | Share of oracle gain captured (router gain ÷ oracle gain) | How close to a perfect router | ✓ | ✓ | ✓ |
| C5 | Score quality: ROC-AUC / precision / recall of "escalated images that really benefited" | Is the uncertainty score a good predictor? | ✓ | ✓ | ✓ |
| C6 | Harm rate: escalations that made the result worse | Hidden cost of escalating | ✓ | ✓ | ✓ |
| C7 | Savings vs always-m / always-l at equal accuracy **(have)** | Headline number (quote with C3) | ✓ | ✓ | ✓ |
| C8 | Router overhead (score computation ms) | Cost of deciding | ✓ | ✓ | ✓ |
| C9 | Threshold stability across splits and datasets | Will it hold on new data? | ✓ | ✓ | ✓ |
| C10 | Score distribution (histogram) per dataset | Explains escalation rates | ✓ | ✓ | ✓ |

## D. Speed / latency
| # | Metric | What it tells us | Mac | CPU | Hailo |
|---|---|---|---|---|---|
| D1 | Per-model latency: median, mean, p90, p95, p99, min, max, std **(have median)** | Typical and worst case | ✓ | ✓ | ✓ |
| D2 | Breakdown: decode, pre-process, inference, post-process (NMS), router logic, drawing/saving | Where the time goes (on Hailo, CPU pre/post may dominate) | ✓ | ✓ | ✓ |
| D3 | Cold start: first-image latency, model load time, app start-up time | User-facing delays | ✓ | ✓ | ✓ |
| D4 | Model switch time **(have, Mac)** | Cost of the cascade | ✓ | ✓ | ✓ |
| D5 | Throughput (images/s) at batch 1, 4, 8 | Photo batch processing | ✓ | ✓ | ~ |
| D6 | Latency vs input size (320 / 480 / 640) | Speed-accuracy knob (Hailo needs one `.hef` per size) | ✓ | ✓ | ~ |
| D7 | Latency vs number of objects in the image | NMS / post-processing scaling | ✓ | ✓ | ✓ |
| D8 | Router end-to-end per photo, sequential vs batched **(have)** | Real-clock router cost | ✓ | ✓ | ✓ |
| D9 | Latency drift over a long run (minutes 0 → 30) | Thermal slowdown | ✓ | ✓ | ✓ |
| D10 | Two models at once (s + l concurrently) | Can the chip run both? (video option 3) | ✓ | ✓ | ✓ |

## E. Video
| # | Metric | What it tells us | Mac | CPU | Hailo |
|---|---|---|---|---|---|
| E1 | FPS and ms/frame (mean, p95, max) **(have)** | Meets 15 / 30 FPS? | ✓ | ✓ | ✓ |
| E2 | Deadline-miss rate (% frames over budget) | Smoothness, not just average | ✓ | ✓ | ✓ |
| E3 | Frame-time jitter (std) | Stutter | ✓ | ✓ | ✓ |
| E4 | Max lag / result delay **(have)** | How stale results get | ✓ | ✓ | ✓ |
| E5 | Dropped/skipped frames | Live-camera behaviour | ✓ | ✓ | ✓ |
| E6 | % frames where l ran **(have)** | Big-model share | ✓ | ✓ | ✓ |
| E7 | Agreement with x per clip **(have)**, leave-one-clip-out | Video accuracy without labels | ✓ | ✓ | ✓ |
| E8 | Temporal stability: box flicker rate, count stability between frames | Visual quality of video output | ✓ | ✓ | ✓ |
| E9 | Tracking: ID switches, track length; MOTA / IDF1 / HOTA if labelled video (MOT15) | Tracker quality | ~ | ~ | ~ |
| E10 | Camera-to-result latency (glass to box) | Real live latency | — | ~ | ~ |

## F. Model complexity
| # | Metric | What it tells us | Mac | CPU | Hailo |
|---|---|---|---|---|---|
| F1 | Parameters **(have)** | Model size | ✓ | ✓ | ✓ |
| F2 | GFLOPs per image at 640 **(have)** | Hardware-independent cost | ✓ | ✓ | ✓ |
| F3 | Router average GFLOPs per image | Hardware-independent router cost | ✓ | ✓ | ✓ |
| F4 | File size: `.pt`, ONNX, `.hef` | Storage and load time | ✓ | ✓ | ✓ |
| F5 | Achieved throughput (GFLOPs ÷ time) vs rated peak (utilisation %) | How well the hardware is used | ✓ | ✓ | ✓ |
| F6 | mAP per GFLOP, mAP per ms | Efficiency ranking | ✓ | ✓ | ✓ |

## G. Resources
| # | Metric | What it tells us | Mac | CPU | Hailo |
|---|---|---|---|---|---|
| G1 | Peak RAM (process RSS) per model and for the router | Fits in 4 GB? | ✓ | ✓ | ✓ |
| G2 | GPU / unified memory used (MPS) | Mac only | ✓ | — | — |
| G3 | CPU utilisation (total and per core) | Headroom for other work | ✓ | ✓ | ✓ |
| G4 | GPU utilisation | Mac: needs `sudo powermetrics` | ~ | — | — |
| G5 | NPU utilisation (`hailortcli monitor`) | Is the chip busy or waiting on the CPU? | — | — | ✓ |
| G6 | Disk footprint: environment, weights, kit | SD card budget | ✓ | ✓ | ✓ |
| G7 | Memory growth over a long run | Leaks | ✓ | ✓ | ✓ |

## H. Power, energy, thermal
| # | Metric | What it tells us | Mac | CPU | Hailo |
|---|---|---|---|---|---|
| H1 | Power draw idle / under load (W) | Mac: `sudo powermetrics`; Pi: `vcgencmd pmic_read_adc` or a USB-C meter | ~ | ✓ | ✓ |
| H2 | Energy per image (J) = power × time | The key edge-device metric | ~ | ✓ | ✓ |
| H3 | Images per joule; mAP per watt | Efficiency for battery/solar use | ~ | ✓ | ✓ |
| H4 | Temperature over time; time to throttle; throttle events | Can it run all day? (Pi hit 75 °C in a short benchmark) | ~ | ✓ | ✓ |
| H5 | Fan speed (Pi Active Cooler) | Cooling margin | — | ✓ | ✓ |

## I. Hailo compilation (lab PC + Pi only)
| # | Metric | What it tells us |
|---|---|---|
| I1 | Compile time per model; success/failure | Practicality of new models |
| I2 | Calibration-set size vs accuracy (e.g. 64 / 256 / 1,024 images) | How much calibration is needed |
| I3 | `.hef` size, number of contexts (multi-context = slower) | Why some models are slow on the chip |
| I4 | Hailo profiler FPS vs our measured FPS | Overhead outside the chip |

## J. Reliability
| # | Metric | What it tells us | Mac | CPU | Hailo |
|---|---|---|---|---|---|
| J1 | Errors/crashes over N images or N hours | Stability | ✓ | ✓ | ✓ |
| J2 | Long-run soak (1 h video): FPS, temperature, memory over time | Deployment readiness | ✓ | ✓ | ✓ |

## K. Statistics attached to every comparison
Sample size, 95% bootstrap interval, random-mix baseline, Spearman rank agreement **(have)**, seeds and split names.

## L. Dataset description (context for every table)
Images, objects per image, object-size mix, class frequency, for COCO holdout, VOC, trial photos and clips.

---

### Needs a decision or permission before measuring
- **Mac power/GPU use (G4, H1–H4):** needs `sudo powermetrics` (run by hand, or skip).
- **Labelled video (E9):** MOT15 download (1.31 GB) or hand-labelling.
- **Robustness (A17):** which degradations and levels.
- **Pi CPU subset size:** full sets take hours on the Pi CPU (l ≈ 2.8 s/image).

---

## Decisions for the Mac run (2026-12-09)
- **Image sets:** the fixed **`bench500`** set = the first 500 images of the COCO holdout (`coco_2000_seed3_holdout`), used on all three platforms. On the Mac, accuracy is also reported on the full COCO holdout (2,000) and VOC 2007 (4,952).
- **Robustness (A17):** on bench500, 5 conditions × 3 levels: blur (Gaussian σ 1 / 2 / 4 px), darkness (brightness × 0.6 / 0.35 / 0.15), noise (Gaussian σ 10 / 25 / 50 grey levels), JPEG quality 50 / 20 / 5, low resolution (downscale to 1/2, 1/4, 1/8 then back up).
- **Speed protocol:** 10 warm-up images discarded, 3 reps; batch sizes 1 / 4 / 8; input sizes 320 / 480 / 640.
- **Video:** the 3 existing clips; soak test = 30 min of continuous video.
- **Labelled video (E9):** skipped for now (MOT15 is a 1.31 GB download; needs a separate OK). Tracking is reported with label-free measures (ID switches, track length, flicker).
- **Mac power/GPU (G4, H1–H4):** `sudo powermetrics` is run by hand alongside the run; the script logs the start and end time of each phase so power can be matched to it.
- **Mac conditions:** plugged in, Low Power Mode off, other apps closed, not used during the run.
