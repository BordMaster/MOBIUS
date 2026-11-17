from collections import deque

import cv2
import numpy as np

from mobius.detection import Detection
from mobius.geometry import xyzToBearing

SENSOR = "mid40"


# The Mid-40 fills its cone a little more every moment, so the detector works on all the
# returns of the last windowS seconds, not on one slice. That assumes the sensor is not
# turning while the window fills.
class LidarDetector:
    def __init__(self, settings):
        self.settings = dict(settings)
        self.slices = deque()
        self.cloud = np.zeros((0, 4), np.float32)
        self.info = {"windowPoints": 0, "gatedPoints": 0, "shots": None, "returns": 0, "returnFraction": None,
                     "groups": 0, "droppedSmall": 0, "droppedSize": 0}

    def reset(self):
        self.slices.clear()

    def addSlice(self, frame):
        if self.slices and frame.tHost < self.slices[-1].tHost:
            self.slices.clear()
        self.slices.append(frame)
        while len(self.slices) > 1 and frame.tHost - self.slices[0].tHost >= self.settings["windowS"]:
            self.slices.popleft()
        return np.concatenate([f.points for f in self.slices])

    def gate(self, points):
        s = self.settings
        x, y, z = points[:, 0], points[:, 1], points[:, 2]
        r = np.sqrt(x * x + y * y + z * z)
        keep = (r >= s["minRangeM"]) & (r <= s["maxRangeM"])
        if s["zMinM"] is not None:
            keep &= z >= s["zMinM"]
        if s["zMaxM"] is not None:
            keep &= z <= s["zMaxM"]
        return points[keep]

    # Top-down grid (x forward, y left): mark the cells that hold a return, close small gaps,
    # and give every connected patch of cells a number. Returns that number for each point.
    def label(self, cloud):
        s = self.settings
        pad = s["closeCells"]
        ix = np.floor(cloud[:, 0] / s["cellM"]).astype(np.int64)
        iy = np.floor(cloud[:, 1] / s["cellM"]).astype(np.int64)
        ix -= ix.min() - pad
        iy -= iy.min() - pad
        grid = np.zeros((int(ix.max()) + pad + 1, int(iy.max()) + pad + 1), np.uint8)
        grid[ix, iy] = 1
        if pad > 0:
            kernel = np.ones((2 * pad + 1, 2 * pad + 1), np.uint8)
            grid = cv2.morphologyEx(grid, cv2.MORPH_CLOSE, kernel)
        count, labels = cv2.connectedComponents(grid, connectivity=8)
        return labels[ix, iy]

    def detect(self, frame):
        s = self.settings
        window = self.addSlice(frame)
        cloud = self.gate(window)
        self.cloud = cloud
        fraction = round(frame.nReturns / frame.nShots, 4) if frame.nShots else None
        self.info = {"windowPoints": len(window), "gatedPoints": len(cloud), "shots": frame.nShots,
                     "returns": frame.nReturns, "returnFraction": fraction,
                     "groups": 0, "droppedSmall": 0, "droppedSize": 0}
        if len(cloud) == 0:
            return []

        labels = self.label(cloud)
        order = np.argsort(labels, kind="stable")
        labels = labels[order]
        pts = cloud[order]
        starts = np.flatnonzero(np.r_[True, labels[1:] != labels[:-1]])
        counts = np.diff(np.r_[starts, len(labels)])
        low = np.minimum.reduceat(pts[:, :3], starts, axis=0)
        extent = np.maximum.reduceat(pts[:, :3], starts, axis=0) - low
        small = counts < s["minPoints"]
        big = extent[:, :2].max(axis=1) > s["maxSizeM"]
        self.info["groups"] = len(starts)
        self.info["droppedSmall"] = int(small.sum())
        self.info["droppedSize"] = int((big & ~small).sum())

        detections = []
        for g in np.flatnonzero(~small & ~big):
            group = pts[starts[g]:starts[g] + counts[g]]
            cx, cy, cz = group[:, :3].mean(axis=0, dtype=np.float64)
            az, el, rangeM = xyzToBearing(cx, cy, cz)
            azAll, elAll, _ = xyzToBearing(group[:, 0], group[:, 1], group[:, 2])
            refl = group[:, 3]
            n = int(counts[g])
            detections.append(Detection(
                SENSOR, frame.tHost, az, el, azAll.max() - azAll.min(), elAll.max() - elAll.min(),
                min(n / s["scorePoints"], 1.0), rangeM=rangeM, extra={
                    "nPoints": n,
                    "minM": [round(float(v), 3) for v in low[g]],
                    "extentM": [round(float(v), 3) for v in extent[g]],
                    "meanRefl": round(float(refl.mean()), 1),
                    "maxRefl": int(refl.max()),
                    "nRetro": int((refl > s["retroReflectivity"]).sum())}))
        detections.sort(key=lambda d: -d.extra["nPoints"])
        return detections
