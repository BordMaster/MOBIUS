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


# Random access to a recording: len(recording) frames, recording[i] is a ThermalFrame.
class Recording:
    def __init__(self, folder):
        self.folder = Path(folder)
        shape = readMeta(self.folder)["frameShape"]
        with open(self.folder / FRAMES_FILE, newline="") as f:
            self.rows = list(csv.DictReader(f))
        self.count = 0
        self.data = None
        if shape and self.rows:
            h, w = shape
            frameBytes = h * w * np.dtype(FRAME_DTYPE).itemsize
            self.count = min(len(self.rows), (self.folder / THERMAL_FILE).stat().st_size // frameBytes)
        if self.count:
            self.data = np.memmap(self.folder / THERMAL_FILE, dtype=FRAME_DTYPE, mode="r", shape=(self.count, h, w))

    def __len__(self):
        return self.count

    def __getitem__(self, i):
        if not 0 <= i < self.count:
            raise IndexError(i)
        row = self.rows[i]
        tDevice = float(row["tDevice"]) if row["tDevice"] else None
        return ThermalFrame(int(row["seq"]), float(row["tHost"]), tDevice, self.data[i].astype(np.float32))

    def close(self):
        self.count = 0
        self.data = None


def replayFrames(folder):
    recording = Recording(folder)
    try:
        for i in range(len(recording)):
            yield recording[i]
    finally:
        recording.close()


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
