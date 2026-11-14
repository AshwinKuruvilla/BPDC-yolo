# Run with the project venv: python docs/tools/charts.py  -> writes docs/figures/chart_*.png
"""Draw the router flowcharts as PNGs for the Word document."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon

OUT = str(__import__('pathlib').Path(__file__).resolve().parent.parent / 'figures') + '/'
BLUE, LIGHT, ORANGE, GREEN, GREY = "#1F4E79", "#EAF1F8", "#FDF0E0", "#E6F2E6", "#555555"


def box(ax, x, y, w, h, text, fill=LIGHT, edge=BLUE, size=9, bold=False):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=fill, ec=edge, lw=1.2))
    ax.text(x, y, text, ha="center", va="center", fontsize=size, color="#111", fontweight="bold" if bold else "normal",
            linespacing=1.35)


def diamond(ax, x, y, w, h, text, size=9):
    ax.add_patch(Polygon([(x, y + h / 2), (x + w / 2, y), (x, y - h / 2), (x - w / 2, y)], closed=True,
                         fc=ORANGE, ec="#C77C1E", lw=1.2))
    ax.text(x, y, text, ha="center", va="center", fontsize=size, color="#111", linespacing=1.3)


def arrow(ax, x1, y1, x2, y2, label=None, lx=0.0, ly=0.0, color=GREY):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="-|>", color=color, lw=1.3, shrinkA=0, shrinkB=0))
    if label:
        ax.text((x1 + x2) / 2 + lx, (y1 + y2) / 2 + ly, label, fontsize=8.5, color="#333",
                ha="center", va="center", bbox=dict(fc="white", ec="none", pad=1))


def canvas(w, h):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(0, w); ax.set_ylim(0, h); ax.axis("off")
    return fig, ax


def save(fig, name):
    fig.savefig(OUT + name, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# 1. Overview
fig, ax = canvas(10.6, 3.2)
box(ax, 0.8, 1.6, 1.2, 0.7, "Image", bold=True)
box(ax, 2.75, 1.6, 1.7, 0.95, "Router\n(score s's\nuncertainty)", fill=ORANGE, edge="#C77C1E")
box(ax, 6.35, 2.45, 2.5, 0.75, "YOLO26-s only\n~36.9 ms", fill=GREEN, edge="#3A7D3A")
box(ax, 6.35, 0.75, 2.5, 0.75, "YOLO26-s, then YOLO26-l\n~140.7 ms", fill="#FBE4E4", edge="#B03A3A")
box(ax, 9.3, 1.6, 2.1, 0.95, "Boxes + labels\n+ confidences\n+ decision log")
arrow(ax, 1.4, 1.6, 1.9, 1.6)
arrow(ax, 3.6, 1.9, 5.1, 2.4)
arrow(ax, 3.6, 1.3, 5.1, 0.8)
ax.text(4.2, 2.45, "easy (~72%)", fontsize=8.5, ha="center", color="#333")
ax.text(4.2, 0.6, "hard (~28%)", fontsize=8.5, ha="center", color="#333")
arrow(ax, 7.6, 2.4, 8.25, 1.9)
arrow(ax, 7.6, 0.8, 8.25, 1.3)
save(fig, "chart_overview.png")

# 2. Single-photo path
fig, ax = canvas(9, 13)
X = 3.6
box(ax, X, 12.4, 2.4, 0.6, "Input image", bold=True)
diamond(ax, X, 11.15, 3.0, 1.2, "shrink_once?\n(OFF on Mac)")
box(ax, 7.3, 11.15, 2.6, 0.9, "Resize once:\nlong side 640,\nremember scale")
box(ax, X, 9.6, 4.4, 0.9, "Step 1: run s at conf 0.1\n~36.9 ms", bold=False)
box(ax, X, 8.1, 5.2, 1.2, "Step 2: count s's boxes\nsure >= 0.5 | mid 0.25-0.5 | low 0.1-0.25\n(small boxes, class conflicts: logged only)")
box(ax, X, 6.65, 4.4, 0.75, "Step 3: score = n_mid + 0.5 x n_low\n(\"mid_low\")")
diamond(ax, X, 5.25, 3.0, 1.3, "Step 4:\nscore >= 5.5 ?")
box(ax, 1.2, 3.55, 2.3, 1.2, "Keep s's boxes\nconf >= 0.25\ntotal ~36.9 ms", fill=GREEN, edge="#3A7D3A")
box(ax, 6.0, 3.55, 2.9, 1.2, "Run l at conf 0.25,\nuse l's boxes instead\ntotal ~140.7 ms", fill="#FBE4E4", edge="#B03A3A")
box(ax, X, 2.05, 4.6, 0.7, "Optional cross-class duplicate removal (OFF)")
box(ax, X, 0.75, 5.4, 0.9, "Step 5: scale boxes back if resized; return boxes\n+ score, decision, time; add a row to router.log", bold=False)
arrow(ax, X, 12.1, X, 11.75)
arrow(ax, X + 1.5, 11.15, 6.0, 11.15, "on", ly=0.2)
arrow(ax, 7.3, 10.7, X + 1.4, 9.95)
arrow(ax, X, 10.55, X, 10.05, "off", lx=0.35)
arrow(ax, X, 9.15, X, 8.7)
arrow(ax, X, 7.5, X, 7.03)
arrow(ax, X, 6.27, X, 5.9)
arrow(ax, X - 1.5, 5.25, 1.2, 4.15, "no (~72%)", lx=-0.35, ly=0.25)
arrow(ax, X + 1.5, 5.25, 6.0, 4.15, "yes (~28%)", lx=0.35, ly=0.25)
arrow(ax, 1.2, 2.95, X - 1.6, 2.4)
arrow(ax, 6.0, 2.95, X + 1.6, 2.4)
arrow(ax, X, 1.7, X, 1.2)
save(fig, "chart_route.png")

# 3. Batch path
fig, ax = canvas(9, 8.4)
X = 3.4
box(ax, X, 7.8, 2.8, 0.6, "Batch of photos", bold=True)
box(ax, X, 6.7, 4.6, 0.75, "Pass 1: run s on EVERY photo (conf 0.1)")
box(ax, X, 5.55, 3.6, 0.65, "Score each photo (mid_low)")
diamond(ax, X, 4.3, 2.8, 1.2, "score >= 5.5 ?")
box(ax, 1.2, 2.75, 2.2, 0.9, "Keep s's boxes\n(conf >= 0.25)", fill=GREEN, edge="#3A7D3A")
box(ax, 6.2, 2.75, 2.3, 0.7, "Add to the l queue", fill="#FBE4E4", edge="#B03A3A")
box(ax, 6.2, 1.6, 3.4, 0.8, "Pass 2: run l ONCE over all\nqueued photos (conf 0.25)", fill="#FBE4E4", edge="#B03A3A")
box(ax, X, 0.45, 4.6, 0.6, "Results in original order + log")
arrow(ax, X, 7.5, X, 7.08)
arrow(ax, X, 6.32, X, 5.88)
arrow(ax, X, 5.22, X, 4.9)
arrow(ax, X - 1.4, 4.3, 1.2, 3.2, "no", lx=-0.25, ly=0.2)
arrow(ax, X + 1.4, 4.3, 6.2, 3.1, "yes", lx=0.25, ly=0.2)
arrow(ax, 6.2, 2.4, 6.2, 2.0)
arrow(ax, 1.2, 2.3, X - 1.3, 0.75)
arrow(ax, 6.2, 1.2, X + 1.3, 0.75)
save(fig, "chart_batch.png")

# 4. Offline tuning pipeline
fig, ax = canvas(10, 11.2)
X = 5.0
box(ax, X, 10.6, 5.0, 0.75, "COCO val2017: 5,000 labelled images\n~/datasets/coco", bold=True)
box(ax, X, 9.45, 4.4, 0.6, "Split into 4 disjoint sets (0 shared images)")
arrow(ax, X, 10.22, X, 9.75)
for i, (lbl, fill) in enumerate([("Tuning\n500", LIGHT), ("Test\n500", LIGHT), ("Final\n2,000", LIGHT),
                                 ("Holdout 2,000\n(untouched\nuntil the end)", ORANGE)]):
    box(ax, 1.4 + i * 2.4, 8.15, 2.0, 1.0, lbl, fill=fill, edge="#C77C1E" if i == 3 else BLUE)
    arrow(ax, X, 9.15, 1.4 + i * 2.4, 8.68)
box(ax, X, 6.6, 7.4, 1.0, "evaluate_models.py: run n, s, m, l, x on every image at conf 0.001\ncache all boxes + real ms in runs/eval/*.pkl")
for i in range(4):
    arrow(ax, 1.4 + i * 2.4, 7.63, 1.4 + i * 2.4, 7.12)
box(ax, 3.7, 5.0, 5.6, 1.0, "tune_router.py on Tuning + Test + Final (3,000 images)\nsimulate ~2,010 rules: 5 scores x thresholds x models")
arrow(ax, 3.7, 6.08, 3.7, 5.52)
box(ax, 3.7, 3.55, 5.6, 1.0, "Pick the CHEAPEST rule with\nmAP >= (always-m mAP - 0.02) + 0.005 margin")
arrow(ax, 3.7, 4.48, 3.7, 4.07)
box(ax, 3.7, 2.2, 5.0, 0.8, "Write it to configs/mac.yaml\n(locked BEFORE the holdout check)", fill=GREEN, edge="#3A7D3A")
arrow(ax, 3.7, 3.03, 3.7, 2.62)
box(ax, 8.5, 2.2, 2.6, 1.3, "final_check.py on\nthe Holdout, once:\nmAP, cost,\nbootstrap", fill=ORANGE, edge="#C77C1E")
arrow(ax, 6.22, 2.2, 7.18, 2.2)
arrow(ax, 8.6, 6.08, 8.6, 2.87, "holdout\ncache", lx=0.55)
box(ax, 8.5, 0.55, 2.8, 0.8, "Real-clock checks:\nlive router vs always-m")
arrow(ax, 8.5, 1.53, 8.5, 0.97)
save(fig, "chart_tuning.png")
print("charts written")

# 5. Video router
fig, ax = canvas(9.5, 12)
X = 3.6
box(ax, X, 11.45, 2.4, 0.6, "New frame", bold=True)
box(ax, X, 10.35, 4.2, 0.8, "Run s on the frame (conf 0.1)\n~33 ms")
box(ax, X, 9.1, 5.0, 0.75, "Time credit += 66.7 ms budget - time spent")
box(ax, X, 7.95, 3.8, 0.65, "Uncertainty score (mid_low)")
diamond(ax, X, 6.55, 3.6, 1.5, "score >= 8 OR\nl not run for\n10 frames?")
diamond(ax, 7.4, 4.75, 3.2, 1.4, "Credit covers\nl (~92 ms)?")
box(ax, 1.9, 3.0, 3.6, 1.5, "Update tracks with s's boxes;\nuse l's label if l saw this\nobject in the last 10 frames", fill=GREEN, edge="#3A7D3A")
box(ax, 7.4, 3.0, 3.4, 1.3, "Run l (~92 ms);\ncredit -= cost;\nstore l's labels on tracks", fill="#FBE4E4", edge="#B03A3A")
box(ax, X + 1.0, 0.85, 5.6, 0.8, "Output boxes + log (time, lag behind stream, big?)")
arrow(ax, X, 11.15, X, 10.75)
arrow(ax, X, 9.95, X, 9.48)
arrow(ax, X, 8.72, X, 8.28)
arrow(ax, X, 7.62, X, 7.3)
arrow(ax, X - 1.8, 6.55, 1.9, 3.75, "no", lx=-0.3)
arrow(ax, X + 1.8, 6.55, 7.4, 5.45, "yes", lx=0.3, ly=0.15)
arrow(ax, 5.8, 4.75, 3.2, 3.75, "no", ly=0.2)
arrow(ax, 7.4, 4.05, 7.4, 3.65, "yes", lx=0.35)
arrow(ax, 1.9, 2.25, X - 0.6, 1.25)
arrow(ax, 7.4, 2.35, X + 2.6, 1.25)
save(fig, "chart_video.png")
print("video chart written")
