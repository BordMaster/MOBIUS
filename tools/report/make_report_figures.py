import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QFontMetricsF, QGuiApplication, QImage, QPainter, QPen

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from mobius import specs
from mobius.config import loadConfig, recordingsDir
from mobius.geometry import xyzToBearing
from mobius.sources.replay import LidarRecording, Oak4Recording

W, H = 1200, 900
CAP_PX = 36
PAD = 18
GAP = 6
GREEN = QColor(60, 255, 120)
WHITE = QColor(255, 255, 255)
PANEL = QColor(0, 0, 0, 215)
DARK = QColor(16, 16, 20)
THERMAL_CROP = (48, 36, 144, 108)
THERMAL_RANGE_C = (20.0, 26.0)
DUMMY_BODY_PX = (108, 115)
STEREO_CROP_X, STEREO_CROP_Y, STEREO_CROP_W = 580, 200, 580
DEPTH_RANGE_M = (1.0, 3.5)
LIDAR_VIEW = (-12.5, 12.5, -15.0, 10.0)
LIDAR_RANGE_M = (1.0, 3.5)
DUMMY_BACK = (-5.0, 0.0, -6.0, -1.0, 1.65, 2.2)
LABEL_PATCH_DEG = (0.8, -2.6)

parser = argparse.ArgumentParser(description="Report versions of the three poster images of the 2026-11-17 scene")
parser.add_argument("outDir")
parser.add_argument("--thermal", default="oakt_dummy_chair_20261117_143914")
parser.add_argument("--thermalFrame", type=int, default=600)
parser.add_argument("--oak4", default="oak4_dummy_chair_20261117_144538")
parser.add_argument("--mid40", default="mid40_dummy_chair_20261117_150103")
parser.add_argument("--only", default="thermal,stereo,lidar")
args = parser.parse_args()

app = QGuiApplication([])
config = loadConfig()
root = recordingsDir(config)
outDir = Path(args.outDir)
outDir.mkdir(parents=True, exist_ok=True)


def readJsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def toQImage(bgr):
    bgr = np.ascontiguousarray(bgr)
    return QImage(bgr.data, bgr.shape[1], bgr.shape[0], bgr.shape[1] * 3, QImage.Format.Format_BGR888).copy()


def capFont(bold):
    size = 20
    while True:
        f = QFont("Segoe UI")
        f.setPixelSize(size)
        f.setBold(bold)
        if QFontMetricsF(f).capHeight() >= CAP_PX:
            return f
        size += 1


BOLD, REGULAR = capFont(True), capFont(False)


def painter(img):
    p = QPainter(img)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.setRenderHint(QPainter.RenderHint.TextAntialiasing)
    p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
    return p


def label(p, text, x, y, anchor, color):
    m = QFontMetricsF(BOLD)
    rect = QRectF(x, y, m.horizontalAdvance(text) + 2 * PAD, m.height() + PAD)
    ax, ay = anchor
    end = QPointF(min(max(ax, rect.left()), rect.right()), min(max(ay, rect.top()), rect.bottom()))
    p.setPen(QPen(color, 4))
    p.drawLine(QPointF(ax, ay), end)
    p.setBrush(color)
    p.drawEllipse(QPointF(ax, ay), 7, 7)
    p.setPen(QPen(color, 3))
    p.setBrush(PANEL)
    p.drawRoundedRect(rect, 10, 10)
    p.setPen(WHITE)
    p.setFont(BOLD)
    p.drawText(QPointF(rect.left() + PAD, rect.top() + PAD / 2 + m.ascent()), text)
    return rect


def box(p, rect, color, width):
    p.setBrush(Qt.BrushStyle.NoBrush)
    p.setPen(QPen(color, width))
    p.drawRect(rect)


def turbo(values, lo, hi):
    gray = np.clip((values - lo) / (hi - lo) * 255, 0, 255).astype(np.uint8)
    return cv2.applyColorMap(255 - gray, cv2.COLORMAP_TURBO)


def turboRamp(n, horizontal):
    ramp = 255 - np.linspace(0, 255, n).astype(np.uint8)
    return cv2.applyColorMap(ramp.reshape(1, -1) if horizontal else ramp[::-1].reshape(-1, 1), cv2.COLORMAP_TURBO)


# a horizontal colour scale with tick labels above it, on a dark strip across the bottom
def hScale(p, left, right, ramp, ticks, lo, hi, unit):
    m = QFontMetricsF(REGULAR)
    barH, top = 30, H - 30 - 30
    p.fillRect(QRectF(left, top - m.height() - 34, right - left, H - top + m.height() + 34), PANEL)
    x0, x1 = left + 40 + m.horizontalAdvance(unit) + 30, right - 90
    p.setPen(WHITE)
    p.setFont(REGULAR)
    p.drawText(QPointF(left + 30, top + barH), unit)
    p.drawImage(QRectF(x0, top, x1 - x0, barH), toQImage(np.repeat(ramp, barH, axis=0)))
    p.setPen(QPen(WHITE, 2))
    p.setBrush(Qt.BrushStyle.NoBrush)
    p.drawRect(QRectF(x0, top, x1 - x0, barH))
    for value, text in ticks:
        tx = x0 + (x1 - x0) * (value - lo) / (hi - lo)
        p.drawLine(QPointF(tx, top - 8), QPointF(tx, top))
        p.drawText(QPointF(tx - m.horizontalAdvance(text.rstrip("+")) / 2, top - 16), text)


def thermal():
    folder = root / args.thermal
    frames = np.memmap(folder / "thermal.f16", dtype="<f2", mode="r").reshape(-1, specs.OAKT_THERMAL_HEIGHT, specs.OAKT_THERMAL_WIDTH)
    temps = frames[args.thermalFrame].astype(np.float32)
    row = readJsonl(folder / "detections.jsonl")[args.thermalFrame]
    main = max(row["detections"], key=lambda d: d["extra"]["peakDeltaC"])
    x0, y0, cw, ch = THERMAL_CROP
    s = W / cw
    lo, hi = THERMAL_RANGE_C
    big = cv2.resize(temps[y0:y0 + ch, x0:x0 + cw], (W, H), interpolation=cv2.INTER_CUBIC)
    gray = np.clip((big - lo) / (hi - lo) * 255, 0, 255).astype(np.uint8)
    canvas = toQImage(cv2.applyColorMap(gray, cv2.COLORMAP_INFERNO)).convertToFormat(QImage.Format.Format_RGB888)
    p = painter(canvas)
    bx, by, bw, bh = main["extra"]["boxPx"]
    rect = QRectF((bx - x0) * s - 12, (by - y0) * s - 12, bw * s + 24, bh * s + 24)
    box(p, rect, GREEN, 6)
    label(p, f"Heat pack +{main['extra']['peakDeltaC']:.0f} °C", 640, 110, (rect.right(), rect.top()), GREEN)
    body = ((DUMMY_BODY_PX[0] - x0) * s, (DUMMY_BODY_PX[1] - y0) * s)
    label(p, "Dummy, room temp.", 40, 470, body, WHITE)
    ramp = cv2.applyColorMap(np.linspace(0, 255, 512).astype(np.uint8).reshape(1, -1), cv2.COLORMAP_INFERNO)
    hScale(p, 0, W, ramp, [(t, f"{t:.0f}" + ("+" if t == hi else "")) for t in np.arange(lo, hi + 0.1, 2)], lo, hi, "°C")
    p.end()
    canvas.save(str(outDir / "fig_thermal.png"))
    print(f"thermal: frame {args.thermalFrame}, crop {THERMAL_CROP}, scale {s:.2f}, heat pack {main['extra']}")


def stereo():
    folder = root / args.oak4
    settings = config["stereo"]
    rows = readJsonl(folder / "detections.jsonl")
    first = [r["detections"][0] for r in rows if r["detections"]]
    conf = np.array([d["extra"]["confidence"] for d in first])
    medRange = float(np.median([d["rangeM"] for d in first if d["rangeM"] is not None]))
    # the same frame make_poster_images.py used: newest depth, best confidence, range nearest the median
    cands = [i for i, r in enumerate(rows) if r["detections"] and r["detections"][0]["extra"]["depthAgeS"] == 0.0
             and r["detections"][0]["extra"]["confidence"] >= conf.max() - 0.01]
    index = min(cands, key=lambda i: abs(rows[i]["detections"][0]["rangeM"] - medRange))
    rec = Oak4Recording(folder)
    frame, det = rec[index], rows[index]["detections"][0]
    rec.close()
    pw = (W - GAP) // 2
    k = pw / STEREO_CROP_W
    cx0, cy0 = STEREO_CROP_X, STEREO_CROP_Y
    ch = int(round(H / k))
    color = cv2.resize(frame.color[cy0:cy0 + ch, cx0:cx0 + STEREO_CROP_W], (pw, H), interpolation=cv2.INTER_AREA)
    per = specs.OAK4_DEPTH_PER_COLOR_PX

    def toDepth(x, y):
        return (specs.OAK4_DEPTH_CX_PX + per * (x - specs.OAK4_COLOR_WIDTH / 2),
                specs.OAK4_DEPTH_CY_PX + per * (y - specs.OAK4_COLOR_HEIGHT / 2))

    dx0, dy0 = [int(round(v)) for v in toDepth(cx0, cy0)]
    dx1, dy1 = [int(round(v)) for v in toDepth(cx0 + STEREO_CROP_W, cy0 + ch)]
    depthM = frame.depth[dy0:dy1, dx0:dx1].astype(np.float32) / 1000
    depthBgr = turbo(depthM, *DEPTH_RANGE_M)
    depthBgr[depthM == 0] = (0, 0, 0)
    depthBgr = cv2.resize(depthBgr, (pw, H), interpolation=cv2.INTER_NEAREST)
    kd = pw / (dx1 - dx0)

    canvas = QImage(W, H, QImage.Format.Format_RGB888)
    canvas.fill(QColor(0, 0, 0))
    p = painter(canvas)
    p.drawImage(0, 0, toQImage(color))
    right = W - pw
    p.drawImage(right, 0, toQImage(depthBgr))
    bx, by, bw, bh = det["extra"]["boxPx"]
    person = QRectF((bx - cx0) * k, (by - cy0) * k, bw * k, bh * k)
    box(p, person, GREEN, 6)
    label(p, "Person", 30, 40, (person.left() + 60, person.top()), GREEN)
    cx, cy = bx + bw / 2, by + bh / 2
    halfW, halfH = bw * settings["centerFraction"] / 2, bh * settings["centerFraction"] / 2
    a = toDepth(cx - halfW, cy - halfH)
    b = toDepth(cx + halfW, cy + halfH)
    sample = QRectF(right + (a[0] - dx0) * kd, (a[1] - dy0) * kd, (b[0] - a[0]) * kd, (b[1] - a[1]) * kd)
    box(p, sample, WHITE, 6)
    label(p, f"{det['rangeM']:.2f} m", right + 330, 40, (sample.center().x(), sample.top()), WHITE)
    lo, hi = DEPTH_RANGE_M
    hScale(p, right, W, turboRamp(512, True), [(1.0, "1"), (2.0, "2"), (3.0, "3")], lo, hi, "m")
    p.end()
    canvas.save(str(outDir / "fig_stereo.png"))
    print(f"stereo: frame {index}, confidence {det['extra']['confidence']}, range {det['rangeM']:.3f}, "
          f"az {det['azDeg']:.2f}, el {det['elDeg']:.2f}, color crop x {cx0}-{cx0 + STEREO_CROP_W} y {cy0}-{cy0 + ch}, "
          f"depth crop x {dx0}-{dx1} y {dy0}-{dy1}")


def lidar():
    folder = root / args.mid40
    rec = LidarRecording(folder)
    frames = [rec[i] for i in range(len(rec))]
    rec.close()
    points = np.concatenate([f.points for f in frames])
    x, y, z, _ = points.T
    rng = np.sqrt(x * x + y * y + z * z)
    az, el = xyzToBearing(x, y, z)[:2]
    a0, a1, e0, e1, r0, r1 = DUMMY_BACK
    back = (az >= a0) & (az <= a1) & (el >= e0) & (el <= e1) & (rng >= r0) & (rng <= r1)
    backRange = float(np.median(rng[back]))
    v0, v1, w0, w1 = LIDAR_VIEW
    size = H
    perDeg = size / (v1 - v0)

    def toPx(a, e):
        return (a - v0) * perDeg, (w1 - e) * perDeg

    px, py = toPx(az, el)
    px, py = px.astype(int), py.astype(int)
    ok = (px >= 0) & (px < size) & (py >= 0) & (py < size)
    order = np.argsort(-rng[ok])
    image = np.zeros((size, size), np.float32)
    image[py[ok][order], px[ok][order]] = rng[ok][order]
    empty = image == 0
    filled = cv2.erode(np.where(empty, 1e9, image).astype(np.float32), np.ones((3, 3), np.uint8))
    image = np.where(empty & (filled < 1e8), filled, image)
    lo, hi = LIDAR_RANGE_M
    rangeBgr = turbo(image, lo, hi)
    rangeBgr[image == 0] = (0, 0, 0)

    canvas = QImage(W, H, QImage.Format.Format_RGB888)
    canvas.fill(DARK)
    p = painter(canvas)
    p.drawImage(0, 0, toQImage(rangeBgr))
    label(p, f"Dummy {backRange:.2f} m", 30, 40, toPx(np.median(az[back]), np.median(el[back])), GREEN)
    label(p, "No return", 470, 560, toPx(*LABEL_PATCH_DEG), WHITE)
    # vertical distance scale in the right-hand column
    m = QFontMetricsF(REGULAR)
    barX, barW, barTop, barBottom = size + 34, 40, 150, H - 60
    p.setPen(WHITE)
    p.setFont(REGULAR)
    p.drawText(QPointF(size + 34, 40 + m.ascent()), "Range, m")
    p.drawImage(QRectF(barX, barTop, barW, barBottom - barTop), toQImage(np.repeat(turboRamp(512, False), barW, axis=1)))
    p.setPen(QPen(WHITE, 2))
    p.setBrush(Qt.BrushStyle.NoBrush)
    p.drawRect(QRectF(barX, barTop, barW, barBottom - barTop))
    for t in np.arange(lo, hi + 0.01, 0.5):
        ty = barBottom - (barBottom - barTop) * (t - lo) / (hi - lo)
        p.drawLine(QPointF(barX + barW, ty), QPointF(barX + barW + 10, ty))
        p.drawText(QPointF(barX + barW + 18, ty + m.capHeight() / 2), f"{t:.1f}")
    p.end()
    canvas.save(str(outDir / "fig_lidar.png"))
    print(f"lidar: back range {backRange:.3f} from {back.sum()} returns, view {LIDAR_VIEW}, {perDeg:.1f} px per deg, "
          f"empty pixels {np.mean(image == 0) * 100:.1f} %")


print(f"label font: {BOLD.pixelSize()} px bold, capitals {QFontMetricsF(BOLD).capHeight():.1f} px; "
      f"{REGULAR.pixelSize()} px regular, capitals {QFontMetricsF(REGULAR).capHeight():.1f} px")
jobs = {"thermal": thermal, "stereo": stereo, "lidar": lidar}
for name in args.only.split(","):
    jobs[name]()
