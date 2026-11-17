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
