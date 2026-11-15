import csv
import json
from datetime import datetime
from pathlib import Path

RECORDINGS_DIR = Path(__file__).resolve().parents[1] / "data" / "recordings"
THERMAL_FILE = "thermal.f16"
FRAMES_FILE = "frames.csv"
META_FILE = "meta.json"
MARKERS_FILE = "markers.csv"
FRAME_DTYPE = "<f2"


class Recorder:
    def __init__(self, name, config, sensor="oakt", depthaiVersion=None, root=RECORDINGS_DIR):
        self.folder = Path(root) / f"{name}_{datetime.now():%Y%m%d_%H%M%S}"
        self.folder.mkdir(parents=True)
        self.count = 0
        self.meta = {"sensor": sensor, "frameShape": None, "dtype": "float16",
                     "startTime": datetime.now().isoformat(timespec="seconds"), "tHostStart": None,
                     "frames": 0, "depthaiVersion": depthaiVersion, "config": config}
        self.dataFile = open(self.folder / THERMAL_FILE, "wb")
        self.framesFile = open(self.folder / FRAMES_FILE, "w", newline="")
        self.frames = csv.writer(self.framesFile)
        self.frames.writerow(["seq", "tHost", "tDevice"])
        self.markersFile = open(self.folder / MARKERS_FILE, "w", newline="")
        self.markers = csv.writer(self.markersFile)
        self.markers.writerow(["tHost", "note"])
        self.markersFile.flush()
        self.writeMeta()

    def writeMeta(self):
        self.meta["frames"] = self.count
        (self.folder / META_FILE).write_text(json.dumps(self.meta, indent=2))

    def add(self, frame):
        shape = list(frame.temps.shape)
        if self.count == 0:
            self.meta["frameShape"] = shape
            self.meta["tHostStart"] = frame.tHost
            self.writeMeta()
        elif shape != self.meta["frameShape"]:
            raise ValueError(f"frame shape {shape} does not match the recording {self.meta['frameShape']}")
        self.dataFile.write(frame.temps.astype(FRAME_DTYPE).tobytes())
        self.dataFile.flush()
        self.frames.writerow([frame.seq, frame.tHost, frame.tDevice])
        self.framesFile.flush()
        self.count += 1

    def addMarker(self, tHost, note):
        self.markers.writerow([tHost, note])
        self.markersFile.flush()

    def close(self):
        for f in (self.dataFile, self.framesFile, self.markersFile):
            f.close()
        self.writeMeta()
