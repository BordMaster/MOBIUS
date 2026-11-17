import numpy as np

from mobius import specs
from mobius.detection import Detection
from mobius.geometry import pixelToBearing

SENSOR = "oak4"


def tanHalf(deg):
    return float(np.tan(np.radians(deg / 2)))


# Half-width and half-height, as tangents, of what an image of this size from the color
# camera shows. The sensor is 4:3. A wider image keeps the full width and loses top and
# bottom, a narrower one keeps the full height. That holds for the 1080p stream; for the
# network's input image it is assumed, see CLAUDE.md.
def imageTangents(size):
    width, height = size
    tanH = tanHalf(specs.OAK4_COLOR_HFOV_DEG)
    tanV = tanHalf(specs.OAK4_COLOR_SENSOR_VFOV_DEG)
    if width / height >= tanH / tanV:
        return tanH, tanH * height / width
    return tanV * width / height, tanV


# A box from the network, [xmin, ymin, xmax, ymax] as fractions of its input image, as
# pixels of the color image. It can reach past the image when the network sees more than
# the color stream shows.
def colorBox(box, nnSize, colorWidth, colorHeight):
    tanH, tanV = imageTangents(nnSize or (colorWidth, colorHeight))
    colorTanH, colorTanV = imageTangents((colorWidth, colorHeight))
    xmin, ymin, xmax, ymax = box
    return [(0.5 + (xmin - 0.5) * tanH / colorTanH) * colorWidth, (0.5 + (ymin - 0.5) * tanV / colorTanV) * colorHeight,
            (0.5 + (xmax - 0.5) * tanH / colorTanH) * colorWidth, (0.5 + (ymax - 0.5) * tanV / colorTanV) * colorHeight]


# Turns the person boxes from the network on the camera into Detections. The bearing comes
# from the box centre, the range from the median of the valid depth in the middle of the
# box (the way last year's target_range_node did it).
#
# The source passes on depth for only some of the color frames, so the last depth image is
# kept and used for up to maxDepthAgeS.
class StereoDetector:
    def __init__(self, settings):
        self.settings = settings
        self.reset()

    def reset(self):
        self.depth = None
        self.tDepth = None
        self.info = {"camera": None, "people": 0, "kept": 0, "withRange": 0, "depthAgeS": None}

    def currentDepth(self, frame):
        if frame.depth is not None:
            self.depth, self.tDepth = frame.depth, frame.tHost
        if self.depth is None:
            return None, None
        age = frame.tHost - self.tDepth
        if age < 0:
            self.depth = None
            return None, None
        if age > self.settings["maxDepthAgeS"]:
            return None, None
        return self.depth, age

    # median depth, in metres along the camera axis, in the middle of a box given in color
    # pixels. None when no pixel there has a valid depth.
    def boxDepth(self, depth, box, colorWidth):
        s = self.settings
        h, w = depth.shape[:2]
        toFull = specs.OAK4_COLOR_WIDTH / colorWidth
        scale = w / specs.OAK4_MONO_WIDTH
        cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
        halfW = (box[2] - box[0]) * s["centerFraction"] / 2
        halfH = (box[3] - box[1]) * s["centerFraction"] / 2
        perPx = specs.OAK4_DEPTH_PER_COLOR_PX
        xs = [(specs.OAK4_DEPTH_CX_PX + perPx * (x * toFull - specs.OAK4_COLOR_WIDTH / 2)) * scale
              for x in (cx - halfW, cx + halfW)]
        ys = [(specs.OAK4_DEPTH_CY_PX + perPx * (y * toFull - specs.OAK4_COLOR_HEIGHT / 2)) * scale
              for y in (cy - halfH, cy + halfH)]
        x1, x2 = max(int(round(xs[0])), 0), min(int(round(xs[1])), w - 1)
        y1, y2 = max(int(round(ys[0])), 0), min(int(round(ys[1])), h - 1)
        if x2 < x1 or y2 < y1:
            return None, 0
        roi = depth[y1:y2 + 1, x1:x2 + 1]
        unit = specs.OAK4_DEPTH_UNITS_PER_M
        valid = roi[(roi >= s["minDepthM"] * unit) & (roi <= s["maxDepthM"] * unit)]
        if valid.size == 0:
            return None, 0
        return float(np.median(valid)) / unit, int(valid.size)

    def detect(self, frame):
        s = self.settings
        depth, age = self.currentDepth(frame)
        colorH, colorW = frame.color.shape[:2]
        tanH, tanV = imageTangents(frame.nnSize or (colorW, colorH))
        hFov, vFov = (2 * float(np.degrees(np.arctan(t))) for t in (tanH, tanV))
        people = [d for d in frame.detections or [] if d["label"] in s["labels"]]

        out = []
        for d in people:
            if d["confidence"] < s["minConfidence"]:
                continue
            xmin, ymin, xmax, ymax = d["box"]
            cx, cy = (xmin + xmax) / 2, (ymin + ymax) / 2
            az, el = pixelToBearing(cx, cy, 1, 1, hFov, vFov)
            left, _ = pixelToBearing(xmin, cy, 1, 1, hFov, vFov)
            right, _ = pixelToBearing(xmax, cy, 1, 1, hFov, vFov)
            _, top = pixelToBearing(cx, ymin, 1, 1, hFov, vFov)
            _, bottom = pixelToBearing(cx, ymax, 1, 1, hFov, vFov)
            box = colorBox(d["box"], frame.nnSize, colorW, colorH)
            depthM, depthPx, rangeM = None, 0, None
            if depth is not None:
                depthM, depthPx = self.boxDepth(depth, box, colorW)
            if depthM is not None:
                # depth is the distance along the camera axis, range is along the ray
                rangeM = depthM * float(np.sqrt(1 + ((2 * cx - 1) * tanH) ** 2 + ((1 - 2 * cy) * tanV) ** 2))
            boxPx = [int(round(v)) for v in (box[0], box[1], box[2] - box[0], box[3] - box[1])]
            extra = {"label": d["label"], "confidence": d["confidence"], "boxPx": boxPx, "depthM": depthM,
                     "depthPx": depthPx, "depthAgeS": None if depthM is None else round(age, 3)}
            out.append(Detection(SENSOR, frame.tHost, az, el, right - left, top - bottom, d["confidence"],
                                 rangeM=rangeM, extra=extra))
        out.sort(key=lambda det: -det.score)
        self.info = {"camera": None if frame.detections is None else len(frame.detections), "people": len(people),
                     "kept": len(out), "withRange": sum(1 for det in out if det.rangeM is not None),
                     "depthAgeS": None if age is None else round(age, 3)}
        return out
