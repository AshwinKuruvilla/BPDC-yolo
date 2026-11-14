"""Assemble the Hugging Face Space folder (runs/space/, gitignored) from the project.

Only what the demo needs is copied, so nothing private is uploaded: app code, the router package,
the CPU config, figures, and freely licensed (Pexels) example photos and clips.

Usage (with the venv active):
    python deploy/build_space.py
    hf upload <user>/bpdc-yolo-demo runs/space . --repo-type space
"""

import shutil
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "runs" / "space"

# Pexels photos only (free licence). Google/iStock/product-site images stay local.
PHOTOS = ["dog_standing_on_dirt.jpg", "dog_lying_by_wall.jpg", "group_of_people_on_steps.jpg",
          "desk_laptop_phone_clutter.jpg", "snowy_crosswalk_cars_people_umbrella.jpg",
          "snowy_street_cars_truck_cyclist.jpg"]
VIDEOS = ["simple.mp4", "cluttered.mp4"]   # Pexels stock clips (720x1280 copies)

README = """---
title: yolo-router demo
emoji: 🚦
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: {gradio}
python_version: "3.12"
app_file: app.py
pinned: false
short_description: Picks the right YOLO26 model size per image and video frame
---

# yolo-router demo (BITS Pilani Dubai)

A router around Ultralytics YOLO26 that runs a fast model first and only uses a bigger model when the fast
one looks unsure, for photos and for video at 15 FPS. Open the **How it works** tab first.

Runs on a free CPU server, so it is slower than the M1 Mac the project was developed on; the app shows
Mac-equivalent timings alongside. Example media: Pexels (free licence).
"""

REQUIREMENTS = """--extra-index-url https://download.pytorch.org/whl/cpu
ultralytics=={ultralytics}
torch
torchvision
imageio-ffmpeg=={imageio}
pyyaml
numpy
matplotlib
"""


def main():
    import gradio
    import imageio_ffmpeg
    import ultralytics
    if OUT.exists():
        shutil.rmtree(OUT)
    (OUT / "configs").mkdir(parents=True)
    for f in ["app.py", "video.py"]:
        shutil.copy(ROOT / f, OUT / f)
    shutil.copytree(ROOT / "yolo_router", OUT / "yolo_router", ignore=shutil.ignore_patterns("__pycache__"))
    for f in ["hf.yaml", "mac.yaml"]:
        shutil.copy(ROOT / "configs" / f, OUT / "configs" / f)
    shutil.copytree(ROOT / "docs" / "figures", OUT / "docs" / "figures")
    ex = OUT / "examples"
    ex.mkdir()
    for f in PHOTOS:
        img = cv2.imread(str(ROOT / "trialpers" / f))
        h, w = img.shape[:2]
        r = 1280 / max(h, w)
        if r < 1:
            img = cv2.resize(img, (round(w * r), round(h * r)), interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(ex / f), img, [cv2.IMWRITE_JPEG_QUALITY, 88])
    for f in VIDEOS:
        shutil.copy(ROOT / "videos" / f, ex / f)
    (OUT / "README.md").write_text(README.format(gradio=gradio.__version__))
    (OUT / "requirements.txt").write_text(REQUIREMENTS.format(ultralytics=ultralytics.__version__,
                                                              imageio=imageio_ffmpeg.__version__))
    (OUT / "packages.txt").write_text("libgl1\nlibglib2.0-0\n")   # system libraries OpenCV needs on Linux
    (OUT / ".gitattributes").write_text("*.mp4 filter=lfs diff=lfs merge=lfs -text\n*.png filter=lfs diff=lfs merge=lfs -text\n"
                                        "*.jpg filter=lfs diff=lfs merge=lfs -text\n")
    files = sorted(p.relative_to(OUT) for p in OUT.rglob("*") if p.is_file())
    size = sum((OUT / p).stat().st_size for p in files) / 1e6
    print(f"Built {OUT} ({len(files)} files, {size:.1f} MB):")
    for p in files:
        print("  ", p)


if __name__ == "__main__":
    main()
