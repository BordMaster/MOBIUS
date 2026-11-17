from pathlib import Path

import cv2
import numpy as np

from mobius.sources.frame import LidarFrame, Oak4Frame, ThermalFrame

SAMPLE_SPACING_S = 1.0
SAMPLE_GLOB = "*_thermal.npy"
LIDAR_SAMPLE_GLOB = "*_cloud.npy"
OAK4_SAMPLE_GLOB = "*_rgb.jpg"


# The survey saved one frame per second without its timestamps, so tHost is made up from
# the sample number and tDevice is None.
def sampleFrames(folder):
    folder = Path(folder)
    if (folder / "samples").is_dir():
        folder = folder / "samples"
    for path in sorted(folder.glob(SAMPLE_GLOB)):
        seq = int(path.name.split("_")[0])
        yield ThermalFrame(seq, seq * SAMPLE_SPACING_S, None, np.load(path).astype(np.float32))


# The Mid-40 survey saved, once a second, the returns of the last second as float32 N x 4
# (x, y, z in metres, reflectivity). Shots without a return were already removed, so nShots
# is not known. tHost is made up from the sample number, as above.
def lidarSampleFrames(folder):
    folder = Path(folder)
    if (folder / "samples").is_dir():
        folder = folder / "samples"
    for path in sorted(folder.glob(LIDAR_SAMPLE_GLOB)):
        seq = int(path.name.split("_")[0])
        points = np.load(path).astype(np.float32).reshape((-1, 4))
        yield LidarFrame(seq, seq * SAMPLE_SPACING_S, None, points, None, len(points))


# The OAK 4 survey saved a color image and a depth image about once a second. There are no
# camera detections in them (the survey ran no network), so detections is None.
def oak4SampleFrames(folder):
    folder = Path(folder)
    if (folder / "samples").is_dir():
        folder = folder / "samples"
    for path in sorted(folder.glob(OAK4_SAMPLE_GLOB)):
        seq = int(path.name.split("_")[0])
        depthPath = folder / f"{seq:04d}_depth_mm.npy"
        depth = np.load(depthPath).astype(np.uint16) if depthPath.exists() else None
        yield Oak4Frame(seq, seq * SAMPLE_SPACING_S, None, cv2.imread(str(path), cv2.IMREAD_COLOR), depth)
