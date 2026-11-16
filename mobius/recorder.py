import csv
import json
from datetime import datetime
from pathlib import Path

from mobius.config import recordingsDir

THERMAL_FILE = "thermal.f16"
FRAMES_FILE = "frames.csv"
META_FILE = "meta.json"
MARKERS_FILE = "markers.csv"
FRAME_DTYPE = "<f2"


class Recorder:
    def __init__(self, name, config, sensor="oakt", depthaiVersion=None, root=None):
        now = datetime.now()
        root = recordingsDir(config) if root is None else Path(root)
        self.folder = root / f"{name}_{now:%Y%m%d_%H%M%S}"
        self.count = 0
        self.started = False
        self.earlyMarkers = []
        self.meta = {"sensor": sensor, "frameShape": None, "dtype": "float16",
                     "startTime": now.isoformat(timespec="seconds"), "tHostStart": None,
                     "frames": 0, "depthaiVersion": depthaiVersion, "config": config}

    # The folder is made when the first frame arrives, so a run that never gets a frame
    # (camera not found) leaves nothing behind.
    def start(self, frame):
        self.folder.mkdir(parents=True)
        self.meta["frameShape"] = list(frame.temps.shape)
        self.meta["tHostStart"] = frame.tHost
        self.dataFile = open(self.folder / THERMAL_FILE, "wb")
        self.framesFile = open(self.folder / FRAMES_FILE, "w", newline="")
        self.frames = csv.writer(self.framesFile)
        self.frames.writerow(["seq", "tHost", "tDevice"])
        self.markersFile = open(self.folder / MARKERS_FILE, "w", newline="")
        self.markers = csv.writer(self.markersFile)
        self.markers.writerow(["tHost", "note"])
        self.markers.writerows(self.earlyMarkers)
        self.markersFile.flush()
        self.writeMeta()
        self.started = True

    def writeMeta(self):
        self.meta["frames"] = self.count
        (self.folder / META_FILE).write_text(json.dumps(self.meta, indent=2))

    def add(self, frame):
        shape = list(frame.temps.shape)
        if not self.started:
            self.start(frame)
        elif shape != self.meta["frameShape"]:
            raise ValueError(f"frame shape {shape} does not match the recording {self.meta['frameShape']}")
        self.dataFile.write(frame.temps.astype(FRAME_DTYPE).tobytes())
        self.dataFile.flush()
        self.frames.writerow([frame.seq, frame.tHost, frame.tDevice])
        self.framesFile.flush()
        self.count += 1

    def addMarker(self, tHost, note):
        if not self.started:
            self.earlyMarkers.append([tHost, note])
            return
        self.markers.writerow([tHost, note])
        self.markersFile.flush()

    def close(self):
        if not self.started:
            return
        for f in (self.dataFile, self.framesFile, self.markersFile):
            f.close()
        self.writeMeta()
