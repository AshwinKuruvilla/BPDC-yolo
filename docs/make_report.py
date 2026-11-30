"""Builds docs/yolo-router_report.pdf.

Needs reportlab, which is NOT in the project's requirements. Run it from a separate environment:
    python3.12 -m venv /tmp/pdfenv && /tmp/pdfenv/bin/pip install reportlab pillow
    /tmp/pdfenv/bin/python docs/make_report.py
Figures are read from runs/ (gitignored), so regenerate those first if they're missing:
runs/detect/predict-2,3,4 (detect.py on trialpers/ with n, m, x) and runs/router/pareto_tune.png (tune_router.py).
"""

from pathlib import Path

from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, Preformatted,
                                SimpleDocTemplate, Spacer, Table, TableStyle)

PROJ = Path(__file__).resolve().parent.parent
OUT = PROJ / "docs" / "yolo-router_report.pdf"
DATE = "30 November 2026"

ACCENT = colors.HexColor("#1F4E79")
LIGHT = colors.HexColor("#EAF1F8")
GRID = colors.HexColor("#B7C9DB")
CODEBG = colors.HexColor("#F4F4F4")
WARN = colors.HexColor("#FDF3E7")

ss = getSampleStyleSheet()
H1 = ParagraphStyle("H1", parent=ss["Heading1"], fontSize=16, textColor=ACCENT, spaceBefore=6, spaceAfter=8, keepWithNext=1)
H2 = ParagraphStyle("H2", parent=ss["Heading2"], fontSize=12.5, textColor=ACCENT, spaceBefore=10, spaceAfter=4, keepWithNext=1)
B = ParagraphStyle("B", parent=ss["BodyText"], fontSize=10, leading=14, spaceAfter=5)
SMALL = ParagraphStyle("S", parent=B, fontSize=8.5, leading=11)
CELL = ParagraphStyle("C", parent=B, fontSize=8.5, leading=11, spaceAfter=0)
CELLB = ParagraphStyle("CB", parent=CELL, fontName="Helvetica-Bold", textColor=colors.white)
BUL = ParagraphStyle("BUL", parent=B, leftIndent=14, bulletIndent=4, spaceAfter=2)
CODEIN = ParagraphStyle("CODEIN", fontName="Courier", fontSize=8, leading=10)
CALLOUT = ParagraphStyle("CALL", parent=B, backColor=LIGHT, borderColor=ACCENT, borderWidth=0.8,
                         borderPadding=7, spaceBefore=6, spaceAfter=12)
CAUTION = ParagraphStyle("CAUT", parent=CALLOUT, backColor=WARN, borderColor=colors.HexColor("#C77C1E"))
CAP = ParagraphStyle("CAP", parent=SMALL, alignment=TA_CENTER, textColor=colors.HexColor("#444444"))
TT = lambda s: f"<font face='Courier'>{s}</font>"

story = []


def P(t, s=B):
    story.append(Paragraph(t, s))


def bullets(items):
    for it in items:
        story.append(Paragraph(it, BUL, bulletText="•"))
    story.append(Spacer(1, 4))


def code(t):
    box = Table([[Preformatted(t.strip("\n"), CODEIN)]], colWidths=[174 * mm])
    box.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), CODEBG), ("BOX", (0, 0), (-1, -1), 0.4, GRID),
                             ("LEFTPADDING", (0, 0), (-1, -1), 6), ("TOPPADDING", (0, 0), (-1, -1), 5),
                             ("BOTTOMPADDING", (0, 0), (-1, -1), 5)]))
    story.append(box)
    story.append(Spacer(1, 8))


def callout(t, style=CALLOUT):
    story.append(Paragraph(t, style))


def table(rows, widths, header=True):
    data = [[Paragraph(str(c), CELLB if (header and i == 0) else CELL) for c in r] for i, r in enumerate(rows)]
    t = Table(data, colWidths=[w * mm for w in widths], repeatRows=1 if header else 0)
    st = [("GRID", (0, 0), (-1, -1), 0.4, GRID), ("VALIGN", (0, 0), (-1, -1), "TOP"),
          ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]
    if header:
        st += [("BACKGROUND", (0, 0), (-1, 0), ACCENT)]
        st += [("BACKGROUND", (0, i), (-1, i), LIGHT) for i in range(2, len(rows), 2)]
    t.setStyle(TableStyle(st))
    story.append(t)
    story.append(Spacer(1, 8))


def image(path, width_mm):
    w, h = PILImage.open(path).size
    return Image(str(path), width=width_mm * mm, height=width_mm * mm * h / w)


def footer(c, doc):
    c.saveState()
    c.setFont("Helvetica", 8)
    c.setFillColor(colors.grey)
    c.drawString(18 * mm, 10 * mm, f"yolo-router project report  |  Ashwin Kuruvilla  |  {DATE}")
    c.drawRightString(192 * mm, 10 * mm, f"Page {doc.page}")
    c.restoreState()


# ================= Title =================
story.append(Spacer(1, 55 * mm))
story.append(Paragraph("yolo-router", ParagraphStyle("T", parent=ss["Title"], fontSize=30, leading=38, spaceAfter=6, textColor=ACCENT)))
story.append(Paragraph("A model router for YOLO26 object detection",
                       ParagraphStyle("ST", parent=ss["Title"], fontSize=15, textColor=colors.HexColor("#333333"))))
story.append(Spacer(1, 10 * mm))
story.append(Paragraph("Project report: setup, experiments, router design and results, limitations and plan",
                       ParagraphStyle("ST2", parent=B, alignment=TA_CENTER, fontSize=11)))
story.append(Spacer(1, 30 * mm))
story.append(Paragraph(f"Ashwin Kuruvilla<br/>BITS Pilani, Dubai Campus<br/>{DATE}",
                       ParagraphStyle("AU", parent=B, alignment=TA_CENTER, fontSize=11, leading=16)))
story.append(PageBreak())

# ================= Summary + contents =================
story.append(Paragraph("Summary", H1))
callout("<b>Result against always-m.</b> A router that runs YOLO26-s on every image and escalates to YOLO26-l only when s "
        "looks uncertain is <b>18% cheaper than always running YOLO26-m (see the correction below), for 0.010 lower mAP50-95</b> "
        "(0.507 vs 0.517; bootstrap 95% range -0.017 to -0.005), measured once on 2,000 COCO images that played no "
        "part in any decision. Measured with a real clock and photos processed in batches, it is <b>22% faster</b> "
        "(69.8 vs 89.9 ms per image). An earlier, smaller test had suggested a tie with m; the larger holdout "
        "corrected that. <b>All costs are from an M1 Mac</b>; the target hardware (Raspberry Pi 5 + AI HAT+ 2) will "
        "have different cost ratios, so the router must be re-tuned there. <b>For video</b>, a router that runs s on "
        "every frame and l only when uncertain and affordable within a 15 FPS budget keeps real time (42.6 ms/frame "
        "live) on three test clips.")
callout("<b>Correction (30 Nov 2026), old mid_low score.</b> At equal cost, a random mix of s and m does about as well: the router is +0.005 mAP on the COCO holdout (95% range -0.002 to +0.012) and -0.001 on VOC (-0.008 to +0.003), so neither difference is statistically clear. The 18% (COCO) and 31% (VOC) savings are only against always running m, and come mostly from accepting slightly lower accuracy. <b>Video:</b> 0.715 was the best of 228 settings on the same 3 clips; replaying it with other timings gave 0.677 to 0.700 (always-s 0.677), so the gain over always-s, and the +0.011 from tracking, may be noise.", CAUTION)
callout("<b>New signal (30 Nov 2026).</b> Photo score rare_unsure (2026-11-30): sum over s's boxes (conf &gt;= 0.1) of class weight x c x (1 - c), where the class weight is 1/(how often the class appears in the 3,000 COCO tuning images). Escalate to l at &gt;= 0.7397. COCO holdout: 0.5061 mAP at 59.2 ms, against a random s/m mix of the same cost +0.012 (95% +0.004 to +0.018), and against the old mid_low score at the same cost +0.006 (+0.002 to +0.011). Real clock, 300 holdout photos: 64.5 ms vs 78.4 ms for a random mix of about equal accuracy. Pascal VOC: no clear difference from random (-0.0004, -0.004 to +0.004). Tried and dropped: fusing s and l boxes (0.5402 vs l alone 0.5403), trees and ridge on box features, s's internal features (2,304 numbers), all no better than rare_unsure. The ceiling (true benefit known) is about +0.037 over random, so most headroom remains. Caveats: the weights suit mAP, which counts all 80 classes equally, and are COCO-specific; another application needs its own weights. The holdout has been looked at several times (never to choose this signal). The video router still uses mid_low.")
story.append(Paragraph("Contents", H2))
for line in ["1. Project goal, scope and decisions", "2. How YOLO works (background)", "3. Environment setup",
             "4. Early experiments: coco128, real photos, video", "5. Router design", "6. Router implementation",
             "7. Evaluation method and baselines", "8. Router v1 results", "9. Video router",
             "10. Scoring without labels, router v2, and the yolo val gap", "11. Target hardware: Raspberry Pi 5 + AI HAT+ 2",
             "12. Limitations and known issues", "13. Plan and next steps",
             "Appendix A: command cheat sheet", "Appendix B: where everything is"]:
    P(line, SMALL)
story.append(PageBreak())

# ================= 1 =================
story.append(Paragraph("1. Project goal, scope and decisions", H1))
P("The professor's side already has YOLO object detection working. <b>Our job is the router</b>: a layer around "
  "YOLO that decides, per image or video frame, which model size to run and how, to get the best accuracy for the "
  "compute available.")
story.append(Paragraph("Professor's decisions (4 Nov 2026)", H2))
bullets(["Build the router. Primary aim: <b>pick the best-fitting model size per input to optimise accuracy vs cost</b>.",
         "The router <b>may transform images</b> (tiling, resizing, enhancement) and <b>post-process outputs</b>. Further recommendations welcome.",
         "Target hardware: <b>Raspberry Pi 5 + Raspberry Pi AI HAT+ 2</b> (Hailo-10H accelerator)."])
story.append(Paragraph("Design decisions (7 Nov 2026)", H2))
table([["Decision", "Choice", "Reason"],
       ["Where to develop", "Mac now, deploy to the Pi later", "Fast iteration; detector kept behind a swappable interface"],
       ["Escalation style", "A: run a cheap model first, then decide", "Decides from real evidence; routes more precisely than guessing from the raw image"],
       ["Photo profile goal", "Lowest average cost while within 0.02 mAP50-95 of always-m", "No real-time deadline for photos"],
       ["Video profile goal", "Best accuracy at a guaranteed 15 FPS (66.7 ms/frame)", "Frames arrive on a schedule"],
       ["Video escalation", "Preferred: big model in the background + tracking. Fallback: big model every k frames + tracking", "Big models exceed the frame budget"],
       ["Numbers", "All costs, thresholds and budgets in per-machine config", "Quantised Hailo models shift confidences and costs"]],
      [32, 62, 76])

# ================= 2 =================
story.append(Paragraph("2. How YOLO works (background)", H1))
story.append(Paragraph("Neural networks and CNNs", H2))
P("A neural network is a large function with millions of adjustable <b>weights</b>. <b>Training</b> shows it labelled "
  "examples, measures the error (the <b>loss</b>) and nudges every weight to reduce it, millions of times. "
  "YOLO is a <b>convolutional neural network (CNN)</b>: early layers respond to edges and colours, middle layers to "
  "parts (ears, wheels), deep layers to whole objects. Each layer also <b>shrinks the image</b> (640x640 input to "
  "80x80, 40x40, 20x20 grids), so a distant object of ~18x26 pixels ends up smaller than one deep-layer cell, "
  "which is why small objects are hard.")
story.append(Paragraph("How boxes come out", H2))
bullets(["Each grid cell predicts boxes for objects centred in it: 4 box numbers plus <b>80 class scores</b> (one per COCO class). The top score is the label; its value is the <b>confidence</b>.",
         "Boxes below the confidence threshold (" + TT("conf") + ", default 0.25) are dropped.",
         "<b>NMS (non-maximum suppression)</b> removes duplicates whose overlap (<b>IoU</b>, intersection over union) with a more confident box of the <i>same class</i> is too high.",
         "Every image is resized so its long side is <b>640 pixels</b> first."])
story.append(Paragraph("Model sizes", H2))
P("The five sizes share one design but differ in <b>width</b> (pattern detectors per layer) and <b>depth</b> "
  "(layers): n 2.4M parameters, s 9.5M, m 20.4M, and x roughly 20x n's file size. Bigger models learn more and finer "
  "patterns: they separate look-alikes, recognise partly hidden objects and pick up small objects. They share the "
  "same limits: only the <b>80 COCO classes</b>, a 640-pixel input, and same-class-only NMS.")

# ================= 3 =================
story.append(Paragraph("3. Environment setup", H1))
table([["Choice", "Reason"],
       ["Python 3.12.15 (Homebrew), not system 3.14.5", "ML libraries lag the newest Python."],
       ["Virtual environment " + TT(".venv/"), "Project-only packages; nothing system-wide."],
       ["Pinned " + TT("requirements.txt"), "ultralytics 8.4.189, torch 2.14.1, torchvision 0.29.1, opencv-python 5.0.0.93."],
       [TT('device="mps"'), "Uses the M1 GPU through Apple's Metal Performance Shaders."],
       ["Datasets in " + TT("~/datasets/"), "coco128 and COCO val2017 (5,000 images + labels, 806 MB) kept outside the repo."],
       ["Git, backed up to private GitHub repo BPDC-yolo", "Weights, outputs, videos and personal photos are gitignored."]],
      [62, 108])

# ================= 4 =================
story.append(Paragraph("4. Early experiments: coco128, real photos, video", H1))
story.append(Paragraph("coco128 (first look at accuracy)", H2))
P(TT("yolo val") + " on coco128 (128 images, 929 objects) gave mAP50-95 of n 0.485, s 0.570, m 0.617: diminishing "
  "returns, with bigger models mainly gaining <b>recall</b>. <b>Caveat:</b> coco128 images come from COCO's training "
  "set, so these numbers are optimistic. Section 7 uses unseen COCO val2017 images instead.")
story.append(Paragraph("Ten real photos (trialpers/), n vs m vs x, verified by hand", H2))
table([["Failure type", "Example", "Fixed by a bigger model?"],
       ["Look-alikes", "bronze dog statue: n 'horse 0.81', m 'dog 0.64', x 'dog 0.85'", "Yes"],
       ["Hidden / overlapping objects", "back row of a group: n 0.33-0.38, x >= 0.83", "Yes, far more confident"],
       ["Small / distant objects", "crowd (7-10 of hundreds found); distant horses", "Partly"],
       ["Duplicate boxes", "one corgi as 'dog' + 'cat'; one car as 'car' + 'truck'", "<b>No</b>, every size"],
       ["Objects outside the 80 classes", "tape -> cup, charger -> mouse, watch -> knife", "<b>No</b>, bigger is more confident in the wrong class"]],
      [42, 78, 50])
imgs = [image(PROJ / f"runs/detect/predict-{n}/dog_statue_bronze.jpg", 50) for n in (2, 3, 4)]
figt = Table([imgs, [Paragraph(c, CAP) for c in ["n: horse 0.81", "m: dog 0.64 (+ horse 0.26)", "x: dog 0.85"]]], colWidths=[56 * mm] * 3)
figt.setStyle(TableStyle([("ALIGN", (0, 0), (-1, -1), "CENTER"), ("VALIGN", (0, 0), (-1, -1), "MIDDLE")]))
story.append(KeepTogether([figt, Paragraph("Figure 1: the same statue through three model sizes.", CAP), Spacer(1, 8)]))
story.append(Paragraph("Video speed, and the timing trap", H2))
P("Two Pexels clips were downscaled to 720x1280: <b>simple</b> (empty office, 268 frames) and <b>cluttered</b> "
  "(film set with people, 912 frames). The first " + TT("video.py") + " used Ultralytics' reported inference time, "
  "which <b>under-counts on Apple's GPU</b> because work runs asynchronously: the timer stops before the GPU finishes. "
  "Since 7 Nov, " + TT("video.py") + " uses the router's " + TT("detect()") + " interface, which waits for the GPU:")
table([["Clip", "Model", "Old reported ms/frame", "<b>Real ms/frame</b>", "Real FPS", "Detections/frame"],
       ["simple", "n", "7.5", "25.0", "40", "5.3"],
       ["simple", "x", "21.4", "153.9", "6.5", "9.6"],
       ["cluttered", "n", "7.5", "23.0", "43", "5.4"],
       ["cluttered", "x", "19.9", "154.8", "6.5", "6.8"]], [24, 18, 38, 30, 24, 36])
P("Only n (and s, see section 7) fit a 15 FPS budget on the Mac. The detection gap between n and x was larger in "
  "the office (lots of small keyboards and mice) than on the film set (large, close people): <b>small objects, not "
  "scene busyness, separate the model sizes</b>.")

# ================= 5 =================
story.append(Paragraph("5. Router design", H1))
code("image -> FIRST MODEL -> uncertainty score -> low:  keep its result\n"
     "                                          -> high: bigger model (or tile)\n"
     "        -> clean up -> result + log entry")
bullets(["<b>First pass:</b> a cheap model runs on every input. Its output tells us how hard the input is.",
         "<b>Uncertainty score:</b> computed from the first model's own output with cheap maths (it must run on the Pi's CPU): counts of middling (0.25-0.5) and weak (0.1-0.25) confidence boxes, small boxes, and overlapping boxes with different classes.",
         "<b>Escalate</b> by thresholds to a bigger model, within the profile's budget.",
         "<b>Log</b> every decision, as tuning data and as training data for a learned router later.",
         "<b>Video:</b> decide every few frames with stickiness; use the previous frame as a free hint; run the big model in the background and carry its labels forward with tracking."])
story.append(Paragraph("Why 'first model, then decide' (style A) and not 'guess from the image' (style B)", H2))
P("Style A pays for the first model twice on escalated images, but routes from real evidence. Style B costs one run, "
  "but guesses from brightness or clutter, which is rough in both directions: it silently loses accuracy and wastes "
  "compute. With a cost goal, routing precision matters more than the double payment. A known blind spot of style A "
  "is <b>confident mistakes</b> (n's 'horse 0.81' looks certain and would not be escalated).")

# ================= 6 =================
story.append(Paragraph("6. Router implementation", H1))
table([["File", "Purpose"],
       [TT("yolo_router/backends.py"), "The " + TT("detect(image, model)") + " interface. UltralyticsBackend (.pt, Mac) times with a real clock and waits for the GPU. HailoBackend is a placeholder for the Pi (.hef)."],
       [TT("yolo_router/detections.py"), "One standard result format (boxes, confidences, classes, real ms) returned by every backend."],
       [TT("yolo_router/router.py"), "Router: first model, uncertainty features and scores, threshold levels, warm-up, decision log."],
       [TT("yolo_router/evaluate.py"), "mAP scoring for any Detections, matching Ultralytics' validator (greedy matching at IoU 0.50-0.95)."],
       [TT("configs/mac.yaml") + ", " + TT("pi.yaml"), "Per-machine models, measured costs, thresholds, router policy and profile targets."],
       [TT("benchmark.py"), "Measures real per-model cost on this machine for the config."],
       [TT("evaluate_models.py"), "Scores fixed models on labelled data and caches every detection; builds disjoint test sets."],
       [TT("tune_router.py"), "Simulates hundreds of router policies from the cache, picks the cheapest reaching the target, checks it on the test set, plots accuracy vs cost."],
       [TT("video.py") + ", " + TT("detect.py"), "Video timing (now honest) and photo viewing tools."]],
      [52, 118])
P("A key choice: the <b>same</b> " + TT("features()") + "/" + TT("score()") + " code drives the live router and the "
  "offline simulation, so tuned numbers describe live behaviour. Checked: live and simulated decisions agreed on "
  "30/30 images.")
code('''
SCORES = {"mid_low": lambda f: f["n_mid"] + 0.5 * f["n_low"], ...}   # candidate uncertainty scores

def route(self, image):
    dets  = self.detector.detect(image, first)          # e.g. "s"
    s     = score(features(dets, cfg), cfg)              # how unsure is it?
    model = choose_model(s, cfg)                         # highest threshold level reached, or None
    if model: dets = self.detector.detect(image, model)  # escalate, e.g. to "l"
    return dets                                          # + score, decision, real ms in dets.extra
''')

# ================= 7 =================
story.append(Paragraph("7. Evaluation method and baselines", H1))
bullets(["<b>Data:</b> COCO val2017 (images the models were not trained on), split into four disjoint sets covering all 5,000 images: tuning (500), test (500), final (2,000) and an untouched <b>holdout</b> (2,000) used once, at the very end.",
         "<b>Accuracy:</b> mAP50-95 with predictions at conf 0.001 (as " + TT("yolo val") + " does). Harness check on coco128: n 0.471 / m 0.609 vs " + TT("yolo val") + " 0.485 / 0.617, consistently ~0.01 lower (single-image vs batched preprocessing), fine for comparisons.",
         "<b>Cost:</b> real wall-clock ms per image, medians over 100 COCO images x 2 runs (" + TT("benchmark.py") + ").",
         "<b>Simulation:</b> every model's detections on every image are cached, so any routing policy's accuracy and cost can be computed in milliseconds."])
table([["Model", "Cost (ms)", "Tuning (500)", "Test (500)", "Final (2,000)", "Holdout (2,000)"],
       ["n", "26.0", "0.406", "0.446", "0.407", "0.393"],
       ["s", "36.9", "0.462", "0.519", "0.478", "0.472"],
       ["m", "80.6", "0.531", "0.559", "0.527", "0.517"],
       ["l", "103.8", "0.541", "0.580", "0.544", "0.535"],
       ["x", "185.0", "0.566", "0.601", "0.571", "0.561"]], [22, 24, 30, 30, 32, 32])
P("mAP50-95 per set. Sets differ in difficulty (the 500-image test set is noticeably easier), so comparisons are only "
  "made <b>within</b> a set. The photo-profile target is always that set's always-m score minus 0.02.")
story.append(Paragraph("How much could a perfect router gain?", H2))
P("An 'oracle' that knows, per image, the cheapest model doing (nearly) as well as the best gives an upper bound. On "
  "the tuning set nano alone was as good as every bigger model on <b>147/500 images (29%)</b>. Reaching the target "
  "with perfect decisions costs ~53-65 ms if only the chosen model ran, or ~65-81 ms as a first-model-then-escalate "
  "cascade: <b>at most ~15-20% cheaper than always-m on Mac costs</b>, because the first model's cost is paid again "
  "on every escalated image.")

# ================= 8 =================
story.append(Paragraph("8. Router results", H1))
story.append(Paragraph("How the result was reached", H2))
table([["Stage", "Router", "Result", "Lesson"],
       ["Tune 500, test 500", "n first", "Passed tuning, <b>failed test</b> (0.530 < 0.539)", "Overfits; s first is better on the Mac"],
       ["Tune 500, test 500", "s first, mid_low >= 5.65 -> l", "Test: 0.560 vs m 0.559, 20% cheaper", "Looked like a tie with m..."],
       ["Fine search on 500", "s first, combined >= 7.5 -> l", "Final 2,000: <b>0.504, misses</b> target 0.507", "...but small sets and a threshold squeezed to the target line were optimistic"],
       ["Tune 3,000 + 0.005 margin", "<b>s first, mid_low >= 5.5 -> l</b>", "<b>Holdout 2,000: 0.507, meets</b> target 0.497", "Final, reportable"]],
      [34, 44, 52, 40])
story.append(Paragraph("Final, reportable numbers (holdout: 2,000 untouched images)", H2))
table([["", "mAP50-95", "Cost per image", "Saving vs always-m"],
       ["Always m", "0.517", "80.6 ms (cost model) / 89.9 ms (real clock)", "-"],
       ["Router, cost model", "<b>0.507</b> (-0.010)", "66.3 ms", "<b>18%</b>"],
       ["Router, real clock, one image at a time", "", "76.5 ms (varies run to run)", "15%"],
       ["Router, real clock, batched photos", "", "<b>69.8 ms</b> (steady)", "<b>22%</b>"]], [58, 30, 52, 30])
bullets(["Bootstrap (300 resamples): router minus always-m = -0.010, 95% range [-0.017, -0.005], inside the 0.02 target in 100% of resamples. It escalated 28% of images to l.",
         "<b>Model switching costs time.</b> On the Mac, s runs ~39 ms back-to-back but ~50 ms right after another model. Processing a batch of photos as 'first model on all, then l on the escalated ones' (" + TT("route_batch()") + ") avoids this, with identical decisions and boxes. Video cannot batch, so the switching cost must be budgeted there, and measured on the Hailo.",
         "<b>Why s first:</b> on the Mac, s costs only ~11 ms more than n but is far more accurate, so far fewer images need the expensive second run.",
         "The simplest score won: middling-confidence boxes plus half-weighted weak boxes. A finer threshold search gained only ~1-2 ms."])
story.append(KeepTogether([image(PROJ / "runs/router/pareto_tune.png", 145),
                           Paragraph("Figure 2: accuracy vs average cost on the 3,000-image tuning set. Grey: simulated router "
                                     "policies. Blue: always one model. Star: chosen policy. The router helps between s and m; "
                                     "above m, plain l or x is better.", CAP), Spacer(1, 8)]))
story.append(Paragraph("Output clean-up and other optimisations (tested, not adopted by default)", H2))
table([["Technique", "Effect (2,000-image final set)", "Decision"],
       ["Cross-class duplicate removal (agnostic NMS)", "Precision 0.723 -> 0.754 and ~750 fewer boxes, but mAP 0.504 -> 0.488", "Option for counting-type uses"],
       ["Per-class confidence thresholds", "F1 0.685 -> 0.675 (thresholds learned on 500 images don't transfer)", "Not used"],
       ["Resize large images once, reuse for the escalated model", "~0-2 ms on the Mac (within noise)", "Off on the Mac; on in the Pi config, to be measured"]],
      [55, 80, 35])

# ================= 9 (video) =================
story.append(Paragraph("9. Video router", H1))
P("Video frames arrive on a schedule (15 FPS = 66.7 ms per frame), so the video router works to a <b>time budget</b>. "
  "s runs on every frame (~33 ms on 720p frames). Each frame earns 66.7 ms of 'credit' and pays its real cost. "
  "When s looks uncertain (mid_low >= 8) or l hasn't run for 10 frames, <b>and</b> the credit covers l (~92 ms), "
  "l runs on that frame. A simple IoU tracker stores l's labels on the tracked objects and reuses them for 10 "
  "frames, correcting s's labels in between.")
story.append(KeepTogether([image(PROJ / "docs/figures/chart_video.png", 140),
                           Paragraph("Figure 3: one step of the video router.", CAP), Spacer(1, 8)]))
P("Tuned by replaying 228 settings over 1,574 cached frames from 3 clips, scored against x's boxes (no human labels "
  "exist for these clips; see section 10):")
table([["All 3 clips, against x", "Agreement", "Mean ms/frame", "Max lag", "Real-time 15 FPS"],
       ["Always s", "0.677", "33.9", "0 ms", "yes"],
       ["Always l", "0.736", "91.9", "23 s", "no"],
       ["<b>Video router</b> (l on 11% of frames)", "<b>0.715</b>", "<b>43.8</b>", "<b>133 ms</b>", "<b>yes</b>"],
       ["Router without tracking", "0.704", "43.8", "133 ms", "yes"],
       ["<b>Live run, cluttered.mp4, real clock</b>", "-", "<b>42.6</b>", "<b>151 ms</b>", "<b>yes</b>"]], [58, 24, 30, 26, 32])
bullets(["At its best setting the router scored 0.715 while staying real-time, but replays with other timings gave 0.677-0.700 (see the correction on page 2).",
         "Leave-one-clip-out: better than always-s on two held-out clips (+0.025, +0.011), a tie on the third (-0.004).",
         "Caveats: only 3 clips; agreement with x stretches gaps about 2x, so real gains are likely about half; always-m "
         "scored below s against x on these clips, a sign that clip-level pseudo scores are rough."])

# ================= 10 (pseudo, v2, val gap) =================
story.append(Paragraph("10. Scoring without labels, router v2, and the yolo val gap", H1))
story.append(Paragraph("Scoring against x when there are no labels", H2))
P("On images with no human labels (video, the professor's images), x's confident boxes (conf >= 0.5) can stand in "
  "as the answers. Validated on the COCO holdout, where real labels exist:")
bullets(["It ranks 28 models and router settings in the same order as real labels (Spearman 0.996), but on a stretched "
         "scale: gaps are about 2-2.5x larger (always-m 0.844 vs 0.517 real).",
         "Tuning against x with x allowed as an escalation target picks x (it agrees with itself): real holdout mAP 0.499, "
         "only just inside the target. With x excluded and the same 0.02 tolerance, the router is safe (real mAP = m) "
         "but only 3% cheaper.",
         "Rules: exclude the reference model, and use a tolerance of ~0.04-0.05 against x for a real 0.02."])
story.append(Paragraph("Router v2: a learned uncertainty score (not adopted)", H2))
table([["Version", "Learned target", "Out-of-fold correlation", "Cost at the same target"],
       ["v1: n_mid + 0.5 n_low", "-", "-", "<b>66.0 ms</b>"],
       ["v2: ridge, 20 features", "boxes gained per image", "0.36", "73.2 ms"],
       ["v2: ridge, 20 features", "does l help? (yes/no)", "0.31", "73.8 ms"]], [46, 46, 38, 40])
P("Both learned models found n_mid (middling boxes) the strongest signal, which is what v1 uses. v1 stays.")
story.append(Paragraph("Why our mAP reads ~0.01 below yolo val", H2))
P("Ultralytics' own val on coco128 (yolo26n) gives 0.487 with rectangular padding and 0.477 with square padding; our "
  "single-image harness gives 0.471. The gap is an image-padding difference, not a scoring bug.")

# ================= 11 (hardware) =================
story.append(Paragraph("11. Target hardware: Raspberry Pi 5 + AI HAT+ 2", H1))
bullets(["The Pi 5 has a GPU (VideoCore VII), but it is for graphics; PyTorch cannot use it, and the CPU alone runs YOLO at only a few FPS.",
         "The <b>AI HAT+ 2</b> adds a <b>Hailo-10H NPU</b> (40 TOPS INT4, 8 GB on-board RAM, PCIe). The router logic runs on the Pi's CPU; YOLO runs on the NPU.",
         "The NPU cannot run .pt files. Each model is compiled to a <b>.hef</b> file, for one fixed input size."])
story.append(Paragraph("Three machines", H2))
code('''
 Mac (develop, .pt) --push--> GitHub --clone--> lab x86 Linux PC (compiles .hef, DFC v5.x)
                                    --clone--> Pi 5 + AI HAT+ 2 (router + .hef)
 lab PC --scp .hef files--> Pi
''')
bullets(["Export with " + TT('model.export(format="hailo")') + " (supported by the installed ultralytics 8.4.189), then compile on the lab's <b>x86_64 Linux</b> PC; it cannot run on the Mac or the Pi.",
         "Compilation <b>quantises</b> to 8-bit integers (Ultralytics: YOLO26n keeps ~93% of mAP50; lower conf by ~0.05) using ~1,024 representative calibration images.",
         "The lab PC is only needed when models change (new size, fine-tune, new input size). Router code goes straight to the Pi via GitHub.",
         "Implications: per-model costs and thresholds must be re-measured on the Pi; whether several models can stay loaded at once (cheap switching) and whether l/x compile well is unverified; tiling is favoured over larger input sizes because each .hef has a fixed size."])

# ================= 10 =================
story.append(Paragraph("12. Limitations and known issues", H1))
callout("<b>Most important:</b> all cost results are from the M1 Mac. The 20% saving depends on the Mac's cost ratios "
        "(especially s being almost as cheap as n). The Hailo-10H's ratios could be very different, and quantisation "
        "shifts exactly the middling confidences the router counts. Treat the result as 'the method works', not 'the "
        "router saves 20%', until re-measured on the Pi.", CAUTION)
table([["Issue", "Impact", "Plan"],
       ["Early test set over-used and too small", "Gave an optimistic 'tie with m'.", "<b>Fixed:</b> re-tuned on 3,000 images with a margin; reported on an untouched 2,000-image holdout."],
       ["Only COCO-style images", "Thresholds may not transfer to the professor's domain.", "Re-tune on labelled domain data when available."],
       ["Cost model ignores model-switching time", "Overstates one-at-a-time savings by a few points on the Mac.", "Batch photos (" + TT("route_batch") + "); measure switching on the Pi."],
       ["Hand-made uncertainty scores", "Routing could be more precise (finer search gained only ~1-2 ms).", "Learned score (router v2) from logs."],
       ["Large images resized twice when escalating", "Measured ~0-2 ms on the Mac.", "Option built; measure on the Pi's slower CPU."],
       ["Router can't reach x-level accuracy", "Above m, plain l/x beat it.", "Fine for the current target."],
       ["Harness ~0.01 below " + TT("yolo val"), "Only matters when comparing with official figures.", "Root-cause if needed."],
       ["Fixed on 7 Nov", TT("video.py") + " timing under-counted on MPS.", "Now uses " + TT("detect()") + "; honest numbers in section 4."]],
      [52, 62, 56])

# ================= 11 =================
story.append(Paragraph("13. Plan and next steps", H1))
table([["Step", "Status", "Work"],
       ["1. Foundation", "Done", "detect() interface, configs, honest timing, benchmark."],
       ["2. Evaluation harness", "Done", "COCO baselines, caching, disjoint tuning/test sets, oracle."],
       ["3. Photo router v1", "Done", "s-first cascade; 18% cheaper than always-m for -0.010 mAP (Mac), but not clearly better than a random s/m mix of equal cost."],
       ["4. Video router", "Done", "s every frame, l within the 15 FPS credit, tracking; 42.6 ms/frame live. Background-thread variant depends on the Hailo."],
       ["5. Output clean-up", "Tested", "Cross-class NMS available as an option; per-class thresholds rejected."],
       ["6. Router v2", "Tried", "Learned linear score lost to v1 (73 vs 66 ms at the same target); v1 kept."],
       ["-. Scoring without labels", "Done", "Pseudo-labels from x validated on COCO (ranking 0.996); used for video."],
       ["7. Pi deployment", "Needs hardware", "Compile .hef on the lab PC, write HailoBackend, benchmark and re-tune on the Pi."]],
      [36, 26, 108])
story.append(Paragraph("Open questions for the professor", H2))
bullets(["Is the hardware available (Pi 5, AI HAT+ 2, camera)? Is the Hailo compiler installed on the lab PC, and can it be reached remotely?",
         "What is the application (live camera, recorded video, photo batches), and the real speed requirement?",
         "Is there labelled data from the target domain (also needed for calibration)?",
         "How will success be judged (cost at fixed accuracy, accuracy at fixed cost, latency)?"])

# ================= Appendices =================
story.append(PageBreak())
story.append(Paragraph("Appendix A: command cheat sheet", H1))
code('''
cd ~/yolo-router && source .venv/bin/activate           # every new terminal

python detect.py --model n --source trialpers/           # boxes on photos, opens Preview
python video.py --source videos/cluttered.mp4 --model x  # honest video timing + annotated copy
python benchmark.py --source ~/datasets/coco/val2017 --limit 100 --reps 2   # real per-model cost

python evaluate_models.py --dataset coco --n-images 500                    # tuning set
python evaluate_models.py --dataset coco --n-images 500 --seed 1 \\
       --exclude runs/eval/coco_500_seed0.pkl --tag test                    # disjoint test set
python tune_router.py --tune runs/eval/coco_500_seed0.pkl runs/eval/coco_500_seed1_test.pkl \\
       runs/eval/coco_2000_seed2_final.pkl --margin 0.005                   # tune on 3,000 images
python final_check.py --eval runs/eval/coco_2000_seed3_holdout.pkl         # one-time honest check
''')
story.append(Paragraph("Appendix B: where everything is", H1))
table([["What", "Location"],
       ["Code repository", "~/yolo-router (git, branch main); backed up to github.com/AshwinKuruvilla/BPDC-yolo (private)"],
       ["Router package / configs", "yolo_router/, configs/mac.yaml, configs/pi.yaml"],
       ["Notes and design decisions", "README.md"],
       ["This report", "docs/yolo-router_report.pdf, built by docs/make_report.py"],
       ["COCO val2017", "~/datasets/coco/ (val2017/ + annotations/instances_val2017.json)"],
       ["Cached detections", "runs/eval/: coco_500_seed0 (tuning), coco_500_seed1_test, coco_2000_seed2_final, coco_2000_seed3_holdout"],
       ["Router plot", "runs/router/pareto_tune.png"],
       ["Test photos / videos", "trialpers/, videos/ (both gitignored)"]],
      [45, 125])

doc = SimpleDocTemplate(str(OUT), pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm, topMargin=16 * mm,
                        bottomMargin=18 * mm, title="yolo-router project report", author="Ashwin Kuruvilla")
doc.build(story, onFirstPage=lambda c, d: None, onLaterPages=footer)
print("wrote", OUT)
