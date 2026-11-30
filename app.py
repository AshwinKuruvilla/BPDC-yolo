"""yolo-router demo app (Gradio): try the router on photos and videos, and read how it works.

Run locally (with the venv active):
    python app.py                # then open http://127.0.0.1:7860
    ROUTER_CONFIG=pi python app.py   # later, on the Raspberry Pi

Tabs: How it works | Photo | Video | Results
"""

import os
import statistics
import subprocess
import tempfile
import time
from pathlib import Path

import cv2
import gradio as gr
import numpy as np

from video import draw
from yolo_router import load_config, make_detector
from yolo_router.router import Router, choose_model, features, score
from yolo_router.video_router import VideoRouter

ROOT = Path(__file__).resolve().parent
FIG = ROOT / "docs" / "figures"
# On Hugging Face Spaces (SPACE_ID is set there) use the CPU demo config; locally the Mac config.
CFG = load_config(os.environ.get("ROUTER_CONFIG", "hf" if os.environ.get("SPACE_ID") else "mac"))
DETECTOR = make_detector(CFG)
ROUTER = Router(CFG, DETECTOR)
RC = CFG["router"]
THRESH = RC["levels"][0]["threshold"]
BIG = RC["levels"][0]["model"]
NAMES = {"n": "YOLO26-n (nano)", "s": "YOLO26-s (small)", "m": "YOLO26-m (medium)",
         "l": "YOLO26-l (large)", "x": "YOLO26-x (extra large)"}
MODES = ["Router (s, then l if unsure)"] + [NAMES[m] for m in ["n", "s", "m", "l", "x"]]
DEMO = CFG.get("demo", {})
EMULATE = bool(DEMO.get("emulate_costs", False))   # on a CPU server: also report Mac-equivalent times
COSTS = CFG["costs_ms"]
MAX_VIDEO_SECONDS = int(os.environ.get("MAX_VIDEO_SECONDS", DEMO.get("max_video_seconds", 15)))
DEFAULT_VIDEO_SECONDS = min(DEMO.get("default_video_seconds", 8), MAX_VIDEO_SECONDS)
# Example files: a bundled examples/ folder (used on the hosted demo), else the local trial folders.
EX_DIR = ROOT / "examples"
PHOTO_EXAMPLES = (sorted(str(p) for p in EX_DIR.glob("*.jp*g")) if EX_DIR.exists() else
                  [str(ROOT / "trialpers" / f) for f in ["dog_statue_bronze.jpg", "dogs_watching_dog_on_tv.jpeg",
                   "crowded_street_pedestrians.jpg", "snowy_crosswalk_cars_people_umbrella.jpg",
                   "desk_laptop_phone_clutter.jpg", "dog_standing_on_dirt.jpg"] if (ROOT / "trialpers" / f).exists()])
VIDEO_EXAMPLES = (sorted(str(p) for p in EX_DIR.glob("*.mp4")) if EX_DIR.exists() else
                  [str(p) for p in [ROOT / "videos" / "simple.mp4", ROOT / "videos" / "cluttered.mp4"] if p.exists()])


def _model_of(mode):
    for k, v in NAMES.items():
        if v == mode:
            return k
    return None


def _annotate(bgr, dets):
    out = bgr.copy()
    draw(out, dets)
    return out[:, :, ::-1]  # back to RGB for display


def _table(dets):
    rows = [[dets.names[int(k)], round(float(c), 2), *[int(v) for v in b]]
            for b, c, k in sorted(zip(dets.xyxy, dets.conf, dets.cls), key=lambda t: -t[1])]
    return rows or [["(nothing found)", "", "", "", "", ""]]


# ---------------------------------------------------------------- Photo
def run_photo(image, mode, conf):
    if image is None:
        raise gr.Error("Upload a photo or click an example first.")
    bgr = np.ascontiguousarray(image[:, :, ::-1])
    model = _model_of(mode)
    if model:  # one fixed model
        d = DETECTOR.detect(bgr, model, conf=conf)
        img = _annotate(bgr, d)
        mac = f" (about **{COSTS[model]:.0f} ms** on the Mac)" if EMULATE else ""
        md = (f"### {NAMES[model]}\n**{len(d)} objects** ({d.summary()}) in **{d.ms:.0f} ms** on this server{mac}.\n\n"
              f"No routing: this model always runs.")
        return img, img, md, _table(d)
    # router: show what the fast model saw and what the router returned
    first = DETECTOR.detect(bgr, RC["first"], conf=0.1)
    f = features(first, RC)
    sc = score(f, RC)
    t0 = time.perf_counter()
    final = ROUTER.route(bgr, conf=conf)
    ms = (time.perf_counter() - t0) * 1000
    esc = final.extra["escalated_to"]
    first_img = _annotate(bgr, first.above(conf))
    verdict = (f"**Escalated to {NAMES[esc]}** because the score {sc:.1f} is at least the threshold {THRESH}."
               if esc else f"**Kept the fast model's answer** because the score {sc:.1f} is below the threshold {THRESH}.")
    md = (f"### Router decision\n"
          f"1. **YOLO26-s** looked first. Its boxes: {f['n_sure']} sure (confidence 0.5 or more), "
          f"**{f['n_mid']} middling** (0.25 to 0.5), **{f['n_low']} faint** (0.1 to 0.25).\n"
          f"2. **Uncertainty score** = middling + half of faint = {f['n_mid']} + 0.5 x {f['n_low']} = **{sc:.1f}**.\n"
          f"3. {verdict}\n\n"
          f"Result: **{len(final)} objects** ({final.summary()}) in **{ms:.0f} ms** on this computer"
          + (f" (about **{COSTS[RC['first']] + (COSTS[esc] if esc else 0):.0f} ms** on the Mac)" if EMULATE else "")
          + ".")
    return first_img, _annotate(bgr, final), md, _table(final)


# ---------------------------------------------------------------- Video
def _to_browser_mp4(src, dst):
    """OpenCV writes mp4v, which browsers won't play; re-encode to H.264 with the bundled ffmpeg."""
    import imageio_ffmpeg
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-i", str(src),
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(dst)], check=True)


def _timeline(ms, big, budget):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(9, 2.8))
    x = np.arange(len(ms))
    colors = ["#c0504d" if b else "#4f81bd" for b in big]
    ax.bar(x, ms, color=colors, width=1.0)
    ax.axhline(budget, color="#333", ls="--", lw=1)
    ax.text(len(ms) * 0.99, budget, f" {1000 / budget:.0f} FPS budget ({budget:.0f} ms)", ha="right", va="bottom", fontsize=8)
    ax.set_xlabel("frame"); ax.set_ylabel("ms"); ax.set_xlim(-1, len(ms))
    ax.set_title("Time per frame (red = big model ran on this frame)", fontsize=10)
    fig.tight_layout()
    path = Path(tempfile.mkdtemp()) / "timeline.png"
    fig.savefig(path, dpi=110); plt.close(fig)
    return str(path)


def run_video(path, mode, seconds, progress=gr.Progress()):
    if not path:
        raise gr.Error("Upload a video or click an example first.")
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    total = int(min(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 1e9, seconds * fps))
    budget = 1000.0 / CFG["profiles"]["video"]["target_fps"]
    model = _model_of(mode)
    vr = None
    if model is None:
        vr = VideoRouter(CFG, DETECTOR)
        vr.warmup()
    else:
        DETECTOR.warmup(model)
    tmp = Path(tempfile.mkdtemp())
    raw, out = tmp / "raw.mp4", tmp / "annotated.mp4"
    writer, ms, big, counts, real = None, [], [], [], []
    lag, max_lag = 0.0, 0.0
    for i in progress.tqdm(range(total), desc="Processing frames"):
        ok, frame = cap.read()
        if not ok:
            break
        t0 = time.perf_counter()
        if vr:
            d = vr.step(frame)
            ran_big = d.extra["ran_big"]
        else:
            d = DETECTOR.detect(frame, model, conf=CFG.get("conf", 0.25))
            ran_big = False
        step = (time.perf_counter() - t0) * 1000
        real.append(step)
        if EMULATE:  # what this frame would have cost on the Mac
            step = COSTS[vr.fast] + (COSTS[vr.big] if ran_big else 0) if vr else COSTS[model]
        if i > 0:  # frame 0 includes warm-up
            ms.append(step); big.append(ran_big); counts.append(len(d))
            lag = max(0.0, lag + step - budget)
            max_lag = max(max_lag, lag)
        draw(frame, d)
        tag = ("BIG MODEL (l)" if ran_big else "fast (s) + tracking") if vr else NAMES[model]
        cv2.putText(frame, tag, (12, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                    (0, 0, 255) if ran_big else (0, 170, 0), 2)
        if writer is None:
            h, w = frame.shape[:2]
            writer = cv2.VideoWriter(str(raw), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        writer.write(frame)
    cap.release()
    if writer:
        writer.release()
    if not ms:
        raise gr.Error("The video was too short or could not be read.")
    _to_browser_mp4(raw, out)
    mean = statistics.mean(ms)
    keeps_up = mean <= budget and max_lag <= 300
    timing = "Mac-equivalent time" if EMULATE else "Average time"
    md = (f"### {'Video router' if vr else NAMES[model]}\n"
          f"- Frames processed: **{len(ms) + 1}** ({len(ms) / fps:.1f} s of video)\n"
          f"- {timing} per frame: **{mean:.1f} ms** (about {1000 / mean:.0f} frames per second)\n"
          + (f"- This free CPU server actually took **{statistics.mean(real[1:]):.0f} ms** per frame (no GPU)\n" if EMULATE else "")
          + (f"- Big model (l) ran on **{sum(big)} frames ({sum(big) / len(big):.0%})**; the other frames used s plus tracking\n" if vr else "")
          + f"- Furthest behind the live stream: **{max_lag:.0f} ms**\n"
          f"- Keeps up with **{1000 / budget:.0f} FPS** real time: **{'yes' if keeps_up else 'no'}**\n"
          f"- Average objects per frame: {sum(counts) / len(counts):.1f}")
    return str(out), md, _timeline(ms, big, budget)


# ---------------------------------------------------------------- Text
HOW_INTRO = f"""
# How the yolo-router works

**The problem.** YOLO is an object detector: it looks at an image and draws a box around each object it
recognises, with a label (person, car, dog...) and a **confidence** between 0 and 1. YOLO26 comes in five sizes,
from **n** (nano) to **x** (extra large). Bigger models are more accurate but much slower:

| Model | Accuracy on unseen COCO photos (mAP50-95) | Time per photo on the Mac |
|---|---|---|
| n | 0.393 | 26 ms |
| s | 0.472 | 37 ms |
| m | 0.517 | 81 ms |
| l | 0.535 | 104 ms |
| x | 0.561 | 185 ms |

Running the biggest model on everything is wasteful, because most images are easy. **The router decides, image
by image, how much model each one needs.** The goal for photos is to stay within 0.02 of the medium model's
accuracy while spending as little time as possible. The goal for video is to keep up with 15 frames per
second.
"""

HOW_PHOTO = f"""
## Photos: "look first, then decide"

1. **YOLO26-s looks first** (about 37 ms). It's fast and fairly accurate.
2. **The router counts s's warning signs.** Each of s's boxes has a confidence. Boxes between 0.25 and 0.5 are
   **middling** (s saw something but isn't sure), and boxes between 0.1 and 0.25 are **faint**.
3. **Uncertainty score = middling + half of faint.** This is cheap arithmetic, small enough for a Raspberry Pi.
4. **If the score is {THRESH} or more, the image goes to YOLO26-l** (about 104 ms more), and l's answer replaces
   s's. Otherwise s's answer is used.

About 72% of photos stop at s, and about 28% go on to l. Try it in the **Photo** tab: it shows what s saw,
the score, and the final answer.
"""

HOW_VIDEO = """
## Video: a time budget

At 15 frames per second each frame has **66.7 ms**. s takes about 33 ms, so every frame saves some time,
like credit in a bank account. When s looks unsure (score 8 or more), or l hasn't run for 10 frames, **and**
the saved credit covers l (about 92 ms), l runs on that frame. That frame takes longer, but the average stays
within budget, so the video keeps up with real time.

Objects are **tracked** from frame to frame by how much their boxes overlap. When l runs, its labels are
remembered on the tracked objects for the next 10 frames, so a mistake by s in between (for example a dog
labelled "cat") is corrected. Try it in the **Video** tab.
"""

HOW_TUNING = """
## How the settings were chosen, and how they were tested

- **Data with known answers.** COCO val2017: 5,000 photos with hand-drawn boxes that the models were **not**
  trained on, split into four separate groups: 3,000 photos for choosing the settings and 2,000 **held back**
  and used only once, for the final check.
- **Every model run once on every photo, results saved.** Thousands of possible router settings could then be
  simulated in seconds. The cheapest setting that met the accuracy goal **with a safety margin** was chosen,
  then **locked** before the held-back photos were looked at.
- **Accuracy** is measured with mAP50-95, the standard score for detectors. It rewards finding each object,
  labelling it correctly and drawing the box tightly. **Cost** is real measured time.
- **A second, completely different dataset** (Pascal VOC 2007, 4,952 photos from Oxford) tested whether the
  router works beyond COCO. It did, unchanged.
- **For video and other images without answers**, x's confident boxes stand in as the answers. On COCO this
  ranked settings almost exactly like the real answers (0.996 agreement).
"""

HOW_HARDWARE = """
## Where it is going: Raspberry Pi 5 + AI HAT+ 2

The final system is meant to run on a **Raspberry Pi 5** with the **AI HAT+ 2**, which adds a Hailo-10H chip
built for neural networks. The models are converted for that chip on a Linux PC, and the router's logic runs
on the Pi itself. The router was built so that only the part that talks to the models changes. Its speeds
and settings will then be re-measured and re-tuned on the Pi, because the Pi's speed ratios will differ
from the Mac's.
"""

RESULTS = """
# Results so far (measured on an M1 Mac)

## Photo router, on photos it had never seen
| Test set | Router accuracy | Always-m accuracy | Router time | Always-m time | Saving |
|---|---|---|---|---|---|
| COCO held-back (2,000 photos) | 0.507 | 0.517 | 66 ms | 81 ms | **18%** |
| Pascal VOC 2007 (4,952 photos, different source) | 0.695 | 0.709 | 56 ms | 81 ms | **31%** |

Both stay within the 0.02 accuracy goal (statistically checked by re-sampling the photos). Measured with a real
clock: 22% faster on COCO and 33% faster on VOC. On VOC, which is easier, s alone almost meets the goal too,
so there the router mainly adds a safety margin.

**How to read this:** the savings are against always running m. At equal cost, a random mix of s and m does about as well: the router is +0.005 mAP on the COCO holdout (95% range -0.002 to +0.012) and -0.001 on VOC (-0.008 to +0.003), so neither difference is statistically clear. The 18% (COCO) and 31% (VOC) savings are only against always running m, and come mostly from accepting slightly lower accuracy.

## Video router (3 clips, 1,574 frames, scored against x)
| | Agreement with x | Time per frame | Keeps up at 15 FPS? |
|---|---|---|---|
| Always s | 0.677 | 34 ms | yes |
| Always l | 0.736 | 92 ms | no (falls 23 s behind) |
| **Video router** | **0.715** | **44 ms** | **yes** (at most 0.15 s behind) |

0.715 is the best of 228 settings tried on these clips; replays with other timings gave 0.677 to 0.700, so the
gain over always-s may be noise.

## What didn't help
- A **learned** uncertainty score (a small model trained on 20 signals) was slower than the simple score at
  the same accuracy, so the simple score stays.
- **Removing duplicate boxes across labels** made output cleaner but lowered accuracy, so it's optional.

## Honest limits
- All times are from the Mac; the Raspberry Pi will differ, and the router will be re-tuned there.
- Only 3 video clips so far.
- Not yet tested on images from the target application.
"""


def build():
    with gr.Blocks(title="yolo-router demo") as demo:
        gr.Markdown("# yolo-router: choosing the right YOLO model for each image\n"
                    "A BITS Pilani Dubai project. Start with **How it works**, then try **Photo** and **Video**."
                    + (f"\n\n> {DEMO['note']}" if DEMO.get("note") else ""))
        with gr.Tab("How it works"):
            gr.Markdown(HOW_INTRO)
            gr.Image(str(FIG / "chart_overview.png"), show_label=False, interactive=False, buttons=[])
            gr.Markdown(HOW_PHOTO)
            gr.Image(str(FIG / "chart_route.png"), show_label=False, interactive=False, height=620, buttons=[])
            gr.Markdown(HOW_VIDEO)
            gr.Image(str(FIG / "chart_video.png"), show_label=False, interactive=False, height=620, buttons=[])
            gr.Markdown(HOW_TUNING)
            gr.Image(str(FIG / "chart_tuning.png"), show_label=False, interactive=False, height=600, buttons=[])
            gr.Markdown(HOW_HARDWARE)

        with gr.Tab("Photo"):
            with gr.Row():
                with gr.Column(scale=1):
                    p_in = gr.Image(type="numpy", label="Photo", sources=["upload", "clipboard"])
                    p_mode = gr.Radio(MODES, value=MODES[0], label="What to run")
                    p_conf = gr.Slider(0.1, 0.9, value=0.25, step=0.05, label="Minimum confidence to show a box")
                    p_btn = gr.Button("Run", variant="primary")
                with gr.Column(scale=2):
                    with gr.Row():
                        p_first = gr.Image(label="What the fast model (s) saw", interactive=False)
                        p_final = gr.Image(label="Final answer", interactive=False)
                    p_md = gr.Markdown()
                    p_tab = gr.Dataframe(headers=["object", "confidence", "x1", "y1", "x2", "y2"], label="Detections",
                                         interactive=False)
            if PHOTO_EXAMPLES:
                gr.Examples(PHOTO_EXAMPLES, inputs=p_in, label="Example photos")
            p_btn.click(run_photo, [p_in, p_mode, p_conf], [p_first, p_final, p_md, p_tab])

        with gr.Tab("Video"):
            with gr.Row():
                with gr.Column(scale=1):
                    v_in = gr.Video(label="Video", sources=["upload"])
                    v_mode = gr.Radio(["Video router (s every frame, l when needed)"] + [NAMES[m] for m in ["n", "s", "l"]],
                                      value="Video router (s every frame, l when needed)", label="What to run")
                    v_sec = gr.Slider(2, MAX_VIDEO_SECONDS, value=DEFAULT_VIDEO_SECONDS, step=1,
                                      label="Seconds of video to process")
                    v_btn = gr.Button("Run", variant="primary")
                with gr.Column(scale=2):
                    v_out = gr.Video(label="Annotated video", interactive=False)
                    v_md = gr.Markdown()
                    v_plot = gr.Image(label="Time per frame", interactive=False)
            if VIDEO_EXAMPLES:
                gr.Examples(VIDEO_EXAMPLES, inputs=v_in, label="Example clips (stock footage)")
            v_btn.click(run_video, [v_in, v_mode, v_sec], [v_out, v_md, v_plot])

        with gr.Tab("Results"):
            gr.Markdown(RESULTS)
            with gr.Row():
                gr.Image(str(FIG / "pareto_coco.png"), label="COCO: accuracy vs time for every simulated router setting",
                         interactive=False)
                gr.Image(str(FIG / "pareto_voc.png"), label="Pascal VOC: the same chart", interactive=False)
    return demo


def _load_users(path):
    """Logins for the shared link, one 'username:password' per line in a private, gitignored file."""
    users = []
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and ":" in line:
            u, pw = line.split(":", 1)
            users.append((u.strip(), pw.strip()))
    return users


if __name__ == "__main__":
    for m in {RC["first"], BIG, CFG["video_router"]["fast"], CFG["video_router"]["big"]}:
        DETECTOR.warmup(m)
    share = os.environ.get("SHARE") == "1"
    auth = None
    if share:
        # A temporary public *.gradio.live link to this computer. Never share without a login.
        auth_file = ROOT / ".demo_auth"
        if not auth_file.exists():
            raise SystemExit("SHARE=1 needs a .demo_auth file with 'username:password' lines.")
        auth = _load_users(auth_file)
        if not auth:
            raise SystemExit(".demo_auth has no 'username:password' lines.")
    build().launch(server_name=os.environ.get("GRADIO_SERVER_NAME", "127.0.0.1"),
                   server_port=int(os.environ.get("PORT", "7860")),
                   theme=gr.themes.Soft(), show_error=True, share=share, auth=auth,
                   auth_message="yolo-router demo (BITS Pilani Dubai). Please log in with the details you were sent.")
