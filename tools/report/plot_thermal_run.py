import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from mobius.config import loadConfig, recordingsDir

# needs matplotlib, which is not in requirements.txt: run it from any Python with numpy and matplotlib
BACKGROUND_COLOR = "#2a78d6"
HEAT_PACK_COLOR = "#eb6834"
INK = "#0b0b0b"
MUTED = "#52514e"
GRID = "#e4e3df"
BAND = "#ecebe7"
GATE_DEG = 3.0
SIZE_IN = (6.5, 3.0)
DPI = 300
FONT_PT = 10

parser = argparse.ArgumentParser(description="Heat pack and background temperature over the thermal capture of 2026-11-17")
parser.add_argument("outPath")
parser.add_argument("--recording", default="oakt_dummy_chair_20261117_143914")
parser.add_argument("--refFrame", type=int, default=600)
args = parser.parse_args()

folder = recordingsDir(loadConfig()) / args.recording
rows = [json.loads(line) for line in (folder / "detections.jsonl").read_text().splitlines() if line.strip()]
t = np.array([r["tHost"] for r in rows]) - rows[0]["tHost"]
ref = max(rows[args.refFrame]["detections"], key=lambda d: d["extra"]["peakDeltaC"])
n = len(rows)
peak, background, threshold = np.full(n, np.nan), np.full(n, np.nan), np.full(n, np.nan)
detected, tracked = np.zeros(n, bool), np.zeros(n, bool)
for i, r in enumerate(rows):
    if not r["valid"]:
        continue
    near = [d for d in r["detections"] if np.hypot(d["azDeg"] - ref["azDeg"], d["elDeg"] - ref["elDeg"]) <= GATE_DEG]
    tracked[i] = any(d["trackId"] == ref["trackId"] for d in r["detections"])
    if near:
        d = max(near, key=lambda d: d["extra"]["peakDeltaC"])
        detected[i] = True
        peak[i] = d["extra"]["peakTempC"]
        background[i] = d["extra"]["peakTempC"] - d["extra"]["peakDeltaC"]
        threshold[i] = background[i] + r["thresholdC"]
invalid = np.flatnonzero([not r["valid"] for r in rows])
valid = n - len(invalid)
print(f"{n} frames, {valid} valid, heat pack detected in {detected.sum()}, tracked in {tracked.sum()}")
print(f"peak median {np.nanmedian(peak):.2f} C, background median {np.nanmedian(background):.2f} C, "
      f"contrast median {np.nanmedian(peak - background):.2f} C, warm-up {t[invalid[0]]:.2f} to {t[invalid[-1] + 1]:.2f} s")

plt.rcParams.update({"font.family": "Times New Roman", "font.size": FONT_PT, "axes.edgecolor": MUTED,
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "xtick.labelcolor": INK, "ytick.labelcolor": INK})
fig = plt.figure(figsize=SIZE_IN, dpi=DPI, facecolor="white")
grid = fig.add_gridspec(2, 1, height_ratios=[5, 1], hspace=0.12, left=0.155, right=0.98, top=0.86, bottom=0.15)
ax = fig.add_subplot(grid[0])
strip = fig.add_subplot(grid[1], sharex=ax)

warmStart, warmEnd = t[invalid[0]], t[invalid[-1] + 1]
for a in (ax, strip):
    a.axvspan(warmStart, warmEnd, color=BAND, lw=0, zorder=0)
ax.text((warmStart + warmEnd) / 2, 30, "Camera\nwarm-up,\nframes\nrejected", ha="center", va="center", color=MUTED,
        fontsize=FONT_PT - 1, linespacing=1.1)
ax.plot(t, background, color=BACKGROUND_COLOR, lw=1.3, label="Background")
ax.plot(t, peak, color=HEAT_PACK_COLOR, lw=1.3, label="Heat pack (hottest pixel)")
ax.plot(t, threshold, color=MUTED, lw=1.0, ls=(0, (4, 3)), label="Detection threshold")
x = 30.0
i = int(np.argmin(np.abs(t - x)))
ax.annotate("", xy=(t[i], peak[i]), xytext=(t[i], background[i]),
            arrowprops={"arrowstyle": "<->", "color": INK, "lw": 0.8, "shrinkA": 0, "shrinkB": 0})
ax.text(t[i] - 0.5, (peak[i] + background[i]) / 2, f"{np.nanmedian(peak - background):.0f} °C", ha="right",
        va="center", color=INK)
ax.set_ylim(15, 45)
ax.set_ylabel("Temperature (°C)")
ax.grid(axis="y", color=GRID, lw=0.6)
ax.set_axisbelow(True)
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
ax.tick_params(labelbottom=False, length=3)
ax.legend(loc="lower left", bbox_to_anchor=(0, 1.02), ncol=3, frameon=False, borderaxespad=0, handlelength=1.8,
          columnspacing=1.4, fontsize=FONT_PT - 1)


def runs(mask):
    edges = np.flatnonzero(np.diff(np.concatenate([[0], mask.astype(int), [0]])))
    return [(t[a], (t[b] if b < n else t[-1] + np.median(np.diff(t))) - t[a]) for a, b in zip(edges[::2], edges[1::2])]


strip.broken_barh(runs(detected), (1.15, 0.7), color=MUTED, lw=0)
strip.broken_barh(runs(tracked), (0.15, 0.7), color=MUTED, lw=0)
strip.set_ylim(0, 2)
strip.set_yticks([1.5, 0.5], [f"Detected ({detected.sum()})", f"Tracked ({tracked.sum()})"])
strip.tick_params(axis="y", length=0)
strip.tick_params(axis="x", length=3)
for side in ("top", "right", "left"):
    strip.spines[side].set_visible(False)
strip.set_xlim(0, np.ceil(t[-1]))
strip.set_xlabel("Time since the first frame (s)")
fig.savefig(args.outPath, dpi=DPI, facecolor="white")
print(f"saved {args.outPath}, {SIZE_IN[0] * DPI:.0f} x {SIZE_IN[1] * DPI:.0f} px")
