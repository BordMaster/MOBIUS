import csv
import json
import time
from pathlib import Path

import numpy as np

from mobius.recorder import FRAME_DTYPE, FRAMES_FILE, MARKERS_FILE, META_FILE, THERMAL_FILE
from mobius.sources.frame import ThermalFrame


# A recording can be given as a path or as just its folder name inside the recordings folder.
def findRecording(name, root):
    for folder in (Path(name), Path(root) / name):
        if (folder / META_FILE).exists():
            return folder
    return None


def readMeta(folder):
    return json.loads((Path(folder) / META_FILE).read_text())


def readMarkers(folder):
    path = Path(folder) / MARKERS_FILE
    if not path.exists():
        return []
    with open(path, newline="") as f:
        return [(float(row["tHost"]), row["note"]) for row in csv.DictReader(f)]


def replayFrames(folder):
    folder = Path(folder)
    shape = readMeta(folder)["frameShape"]
    with open(folder / FRAMES_FILE, newline="") as f:
        rows = list(csv.DictReader(f))
    if not shape or not rows:
        return
    h, w = shape
    frameBytes = h * w * np.dtype(FRAME_DTYPE).itemsize
    count = min(len(rows), (folder / THERMAL_FILE).stat().st_size // frameBytes)
    if count == 0:
        return
    data = np.memmap(folder / THERMAL_FILE, dtype=FRAME_DTYPE, mode="r", shape=(count, h, w))
    try:
        for i in range(count):
            row = rows[i]
            tDevice = float(row["tDevice"]) if row["tDevice"] else None
            yield ThermalFrame(int(row["seq"]), float(row["tHost"]), tDevice, data[i].astype(np.float32))
    finally:
        del data


def paceFrames(frames):
    tFirst = None
    tWall = None
    for frame in frames:
        if tFirst is None:
            tFirst = frame.tHost
            tWall = time.monotonic()
        wait = (frame.tHost - tFirst) - (time.monotonic() - tWall)
        if wait > 0:
            time.sleep(wait)
        yield frame
