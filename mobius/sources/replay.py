import csv
import json
import time
from pathlib import Path

import cv2
import numpy as np

from mobius.recorder import (COLOR_FILE, DEPTH_FILE, FRAME_DTYPE, FRAMES_FILE, LIDAR, MARKERS_FILE, META_FILE, OAK4,
                             POINTS_FILE, THERMAL, THERMAL_FILE)
from mobius.sources.frame import LIDAR_POINT_DTYPE, LidarFrame, Oak4Frame, ThermalFrame, lidarPoints


# A recording can be given as a path or as just its folder name inside the recordings folder.
def findRecording(name, root):
    for folder in (Path(name), Path(root) / name):
        if (folder / META_FILE).exists():
            return folder
    return None


def readMeta(folder):
    return json.loads((Path(folder) / META_FILE).read_text())


def recordingSensor(folder):
    return readMeta(folder).get("sensor", THERMAL)


def number(text, kind=float):
    return kind(text) if text else None


def readMarkers(folder):
    path = Path(folder) / MARKERS_FILE
    if not path.exists():
        return []
    with open(path, newline="") as f:
        return [(float(row["tHost"]), row["note"]) for row in csv.DictReader(f)]


# Random access to a thermal recording: len(recording) frames, recording[i] is a ThermalFrame.
class Recording:
    def __init__(self, folder):
        self.folder = Path(folder)
        if recordingSensor(self.folder) != THERMAL:
            raise ValueError(f"{self.folder} is a {recordingSensor(self.folder)} recording, not a thermal one")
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
        return ThermalFrame(int(row["seq"]), float(row["tHost"]), number(row["tDevice"]),
                            self.data[i].astype(np.float32))

    def close(self):
        self.count = 0
        self.data = None


# The same for a lidar recording: recording[i] is a LidarFrame. A slice whose points were
# cut off by a crash is left out.
class LidarRecording:
    def __init__(self, folder):
        self.folder = Path(folder)
        if recordingSensor(self.folder) != LIDAR:
            raise ValueError(f"{self.folder} is a {recordingSensor(self.folder)} recording, not a lidar one")
        with open(self.folder / FRAMES_FILE, newline="") as f:
            self.rows = list(csv.DictReader(f))
        onDisk = (self.folder / POINTS_FILE).stat().st_size // LIDAR_POINT_DTYPE.itemsize
        self.count = 0
        for row in self.rows:
            if int(row["pointStart"]) + int(row["nReturns"]) > onDisk:
                break
            self.count += 1
        self.data = None
        if onDisk:
            self.data = np.memmap(self.folder / POINTS_FILE, dtype=LIDAR_POINT_DTYPE, mode="r", shape=(onDisk,))

    def __len__(self):
        return self.count

    def __getitem__(self, i):
        if not 0 <= i < self.count:
            raise IndexError(i)
        row = self.rows[i]
        start, n = int(row["pointStart"]), int(row["nReturns"])
        points = lidarPoints(self.data[start:start + n]) if n else np.zeros((0, 4), np.float32)
        return LidarFrame(int(row["seq"]), float(row["tHost"]), number(row["tDevice"]), points,
                          number(row["nShots"], int), n, int(row["status"]))

    def close(self):
        self.count = 0
        self.data = None


# The same for an OAK 4 recording: recording[i] is an Oak4Frame with the color image, the
# depth image if that frame had one, and the camera's detections. A frame whose images were
# cut off by a crash is left out.
class Oak4Recording:
    def __init__(self, folder):
        self.folder = Path(folder)
        if recordingSensor(self.folder) != OAK4:
            raise ValueError(f"{self.folder} is a {recordingSensor(self.folder)} recording, not an OAK 4 one")
        nnSize = readMeta(self.folder).get("nnSize")
        self.nnSize = tuple(nnSize) if nnSize else None
        with open(self.folder / FRAMES_FILE, newline="") as f:
            self.rows = list(csv.DictReader(f))
        self.color = self.openData(COLOR_FILE)
        self.depth = self.openData(DEPTH_FILE)
        self.count = 0
        for row in self.rows:
            if self.end(row, "color") > self.size(self.color) or self.end(row, "depth") > self.size(self.depth):
                break
            self.count += 1

    def openData(self, name):
        path = self.folder / name
        if not path.exists() or path.stat().st_size == 0:
            return None
        return np.memmap(path, dtype=np.uint8, mode="r")

    def size(self, data):
        return 0 if data is None else len(data)

    def end(self, row, name):
        return int(row[f"{name}Start"]) + int(row[f"{name}Bytes"]) if row[f"{name}Bytes"] else 0

    def image(self, data, row, name, flags):
        start = int(row[f"{name}Start"])
        return cv2.imdecode(np.asarray(data[start:start + int(row[f"{name}Bytes"])]), flags)

    def __len__(self):
        return self.count

    def __getitem__(self, i):
        if not 0 <= i < self.count:
            raise IndexError(i)
        row = self.rows[i]
        depth = self.image(self.depth, row, "depth", cv2.IMREAD_UNCHANGED) if row["depthBytes"] else None
        detections = json.loads(row["detections"]) if row["detections"] else None
        return Oak4Frame(int(row["seq"]), float(row["tHost"]), number(row["tDevice"]),
                         self.image(self.color, row, "color", cv2.IMREAD_COLOR), depth, detections,
                         self.nnSize, number(row["tDepth"]), number(row["tDet"]))

    def close(self):
        self.count = 0
        self.color = None
        self.depth = None


READERS = {THERMAL: Recording, LIDAR: LidarRecording, OAK4: Oak4Recording}


def openRecording(folder):
    return READERS.get(recordingSensor(folder), Recording)(folder)


# Frames of a recording from any of the sensors, in order.
def replayFrames(folder):
    recording = openRecording(folder)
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
