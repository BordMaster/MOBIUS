import cv2
import numpy as np

from mobius import specs
from mobius.detection import Detection
from mobius.geometry import pixelToBearing

SENSOR = "oakt"
MAD_TO_SIGMA = 1.4826
POLARITY_SIGNS = {"hot": (1,), "cold": (-1,), "both": (1, -1)}


class ThermalDetector:
    def __init__(self, settings):
        if settings["polarity"] not in POLARITY_SIGNS:
            raise ValueError(f"polarity must be one of {list(POLARITY_SIGNS)}, got {settings['polarity']!r}")
        self.settings = dict(settings)
        self.info = {"valid": False, "medianC": None, "noiseC": None, "thresholdC": None}
        self.keep = None
        self.keepShape = None

    def bearing(self, x, y, shape):
        return pixelToBearing(x, y, shape[1], shape[0], specs.OAKT_THERMAL_HFOV_DEG, specs.OAKT_THERMAL_VFOV_DEG)

    def background(self, temps):
        s = self.settings
        h, w = temps.shape
        small = cv2.resize(temps, (w // s["backgroundShrink"], h // s["backgroundShrink"]),
                           interpolation=cv2.INTER_AREA)
        small = cv2.medianBlur(small, s["backgroundMedianPx"])
        return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)

    def elevationMask(self, shape):
        s = self.settings
        if s["minElDeg"] is None and s["maxElDeg"] is None:
            return None
        if self.keepShape != shape:
            ys, xs = np.mgrid[0:shape[0], 0:shape[1]]
            _, el = self.bearing(xs + 0.5, ys + 0.5, shape)
            keep = np.ones(shape, dtype=bool)
            if s["minElDeg"] is not None:
                keep &= el >= s["minElDeg"]
            if s["maxElDeg"] is not None:
                keep &= el <= s["maxElDeg"]
            self.keep = keep
            self.keepShape = shape
        return self.keep

    def detect(self, frame):
        s = self.settings
        temps = frame.temps
        medianC = float(np.median(temps))
        self.info = {"valid": medianC >= s["minValidMedianC"], "medianC": round(medianC, 2),
                     "noiseC": None, "thresholdC": None}
        if not self.info["valid"]:
            return []

        contrast = temps - self.background(temps)
        keep = self.elevationMask(temps.shape)
        values = contrast if keep is None else contrast[keep]
        if values.size == 0:
            return []
        noise = MAD_TO_SIGMA * float(np.median(np.abs(values - np.median(values))))
        threshold = max(s["kSigma"] * noise, s["minDeltaC"])
        self.info["noiseC"] = round(noise, 3)
        self.info["thresholdC"] = round(threshold, 3)

        detections = []
        for sign in POLARITY_SIGNS[s["polarity"]]:
            mask = sign * contrast > threshold
            if keep is not None:
                mask &= keep
            detections += self.blobs(frame, sign, contrast, mask, threshold)
        detections.sort(key=lambda d: -abs(d.extra["peakDeltaC"]))
        return detections

    def blobs(self, frame, sign, contrast, mask, threshold):
        s = self.settings
        shape = frame.temps.shape
        count, labels, stats, centroids = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
        found = []
        for i in range(1, count):
            x, y, w, h, area = (int(v) for v in stats[i])
            if area < s["minAreaPx"] or area > s["maxAreaPx"]:
                continue
            patch = np.where(labels[y:y + h, x:x + w] == i, sign * contrast[y:y + h, x:x + w], -np.inf)
            py, px = np.unravel_index(int(patch.argmax()), patch.shape)
            peak = float(patch[py, px])
            cx, cy = float(centroids[i][0]) + 0.5, float(centroids[i][1]) + 0.5
            az, el = self.bearing(cx, cy, shape)
            azLeft, _ = self.bearing(x, cy, shape)
            azRight, _ = self.bearing(x + w, cy, shape)
            _, elTop = self.bearing(cx, y, shape)
            _, elBottom = self.bearing(cx, y + h, shape)
            score = min(max((peak - threshold) / s["scoreSpanC"], 0.0), 1.0)
            found.append(Detection(SENSOR, frame.tHost, az, el, azRight - azLeft, elTop - elBottom, score, extra={
                "peakDeltaC": round(sign * peak, 2),
                "peakTempC": round(float(frame.temps[y + py, x + px]), 2),
                "areaPx": area,
                "boxPx": [x, y, w, h]}))
        return found
