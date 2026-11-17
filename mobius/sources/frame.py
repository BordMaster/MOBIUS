import numpy as np


class ThermalFrame:
    def __init__(self, seq, tHost, tDevice, temps):
        self.seq = seq
        self.tHost = tHost
        self.tDevice = tDevice
        self.temps = temps


# A lidar point as the Mid-40 sends it and as a recording stores it: mm and reflectivity 0-255.
LIDAR_POINT_DTYPE = np.dtype([("x", "<i4"), ("y", "<i4"), ("z", "<i4"), ("refl", "u1")])
MM_PER_M = 1000


# points: float32 N x 4 (x, y, z in metres, reflectivity), real returns only.
# Livox frame: x forward, y left, z up. nShots is None when the source does not know it.
class LidarFrame:
    def __init__(self, seq, tHost, tDevice, points, nShots, nReturns, status=0):
        self.seq = seq
        self.tHost = tHost
        self.tDevice = tDevice
        self.points = points
        self.nShots = nShots
        self.nReturns = nReturns
        self.status = status


# Live and replay both go through lidarPoints, so a recording gives the detector the same
# float32 values the sensor did. lidarRaw gets the mm back exactly for points made that way.
def lidarPoints(raw):
    points = np.empty((len(raw), 4), np.float32)
    for i, name in enumerate(("x", "y", "z")):
        points[:, i] = raw[name].astype(np.float32) / MM_PER_M
    points[:, 3] = raw["refl"]
    return points


def lidarRaw(points):
    raw = np.empty(len(points), LIDAR_POINT_DTYPE)
    mm = np.rint(points[:, :3].astype(np.float64) * MM_PER_M)
    for i, name in enumerate(("x", "y", "z")):
        raw[name] = mm[:, i]
    raw["refl"] = np.clip(np.rint(points[:, 3]), 0, 255)
    return raw


# One color frame from the OAK 4 with what the camera sent along with it.
# color: uint8 H x W x 3, BGR.
# depth: uint16 mm, 0 = no value, in the rectified left camera's image. None when this
# frame has no depth (stream off, or not one of the depth frames the source passes on).
# detections: what the network on the camera found: a list of dicts with label, confidence
# and box [xmin, ymin, xmax, ymax] as fractions of the network's input image. None when
# there is no network result for this frame. nnSize is that input image's (width, height).
# tDepth and tDet are the device times of the depth frame and network result that were
# matched to this color frame.
class Oak4Frame:
    def __init__(self, seq, tHost, tDevice, color, depth=None, detections=None, nnSize=None, tDepth=None, tDet=None):
        self.seq = seq
        self.tHost = tHost
        self.tDevice = tDevice
        self.color = color
        self.depth = depth
        self.detections = detections
        self.nnSize = nnSize
        self.tDepth = tDepth
        self.tDet = tDet
