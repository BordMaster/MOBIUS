import csv
import json
from datetime import datetime
from pathlib import Path

from mobius.config import recordingsDir
from mobius.sources.frame import LIDAR_POINT_DTYPE, lidarRaw

THERMAL = "oakt"
LIDAR = "mid40"
THERMAL_FILE = "thermal.f16"
POINTS_FILE = "points.bin"
FRAMES_FILE = "frames.csv"
META_FILE = "meta.json"
MARKERS_FILE = "markers.csv"
FRAME_DTYPE = "<f2"
THERMAL_COLUMNS = ["seq", "tHost", "tDevice"]
LIDAR_COLUMNS = ["seq", "tHost", "tDevice", "nShots", "nReturns", "status", "pointStart"]
POINT_FORMAT = "x, y, z int32 mm then reflectivity uint8, little-endian, returns only"


# One recording folder per run, for either sensor. Thermal frames go to thermal.f16, lidar
# slices to points.bin (returns only, as the sensor sends them). frames.csv has one row per
# frame or slice; for the lidar it also says where the slice's points start in points.bin.
class Recorder:
    def __init__(self, name, config, sensor=THERMAL, depthaiVersion=None, root=None):
        if sensor not in (THERMAL, LIDAR):
            raise ValueError(f"no recording format for sensor {sensor!r}")
        now = datetime.now()
        root = recordingsDir(config) if root is None else Path(root)
        self.folder = root / f"{name}_{now:%Y%m%d_%H%M%S}"
        self.sensor = sensor
        self.count = 0
        self.points = 0
        self.started = False
        self.earlyMarkers = []
        startTime = now.isoformat(timespec="seconds")
        if sensor == LIDAR:
            self.meta = {"sensor": sensor, "pointFormat": POINT_FORMAT, "pointBytes": LIDAR_POINT_DTYPE.itemsize,
                         "startTime": startTime, "tHostStart": None, "frames": 0, "points": 0, "config": config}
        else:
            self.meta = {"sensor": sensor, "frameShape": None, "dtype": "float16",
                         "startTime": startTime, "tHostStart": None,
                         "frames": 0, "depthaiVersion": depthaiVersion, "config": config}

    # The folder is made when the first frame arrives, so a run that never gets a frame
    # (camera not found) leaves nothing behind.
    def start(self, frame):
        self.folder.mkdir(parents=True)
        if self.sensor == THERMAL:
            self.meta["frameShape"] = list(frame.temps.shape)
        self.meta["tHostStart"] = frame.tHost
        self.dataFile = open(self.folder / (POINTS_FILE if self.sensor == LIDAR else THERMAL_FILE), "wb")
        self.framesFile = open(self.folder / FRAMES_FILE, "w", newline="")
        self.frames = csv.writer(self.framesFile)
        self.frames.writerow(LIDAR_COLUMNS if self.sensor == LIDAR else THERMAL_COLUMNS)
        self.markersFile = open(self.folder / MARKERS_FILE, "w", newline="")
        self.markers = csv.writer(self.markersFile)
        self.markers.writerow(["tHost", "note"])
        self.markers.writerows(self.earlyMarkers)
        self.markersFile.flush()
        self.writeMeta()
        self.started = True

    def writeMeta(self):
        self.meta["frames"] = self.count
        if self.sensor == LIDAR:
            self.meta["points"] = self.points
        (self.folder / META_FILE).write_text(json.dumps(self.meta, indent=2))

    def add(self, frame):
        if not self.started:
            self.start(frame)
        if self.sensor == LIDAR:
            row = self.addLidar(frame)
        else:
            row = self.addThermal(frame)
        self.dataFile.flush()
        self.frames.writerow(row)
        self.framesFile.flush()
        self.count += 1

    def addThermal(self, frame):
        shape = list(frame.temps.shape)
        if shape != self.meta["frameShape"]:
            raise ValueError(f"frame shape {shape} does not match the recording {self.meta['frameShape']}")
        self.dataFile.write(frame.temps.astype(FRAME_DTYPE).tobytes())
        return [frame.seq, frame.tHost, frame.tDevice]

    def addLidar(self, frame):
        raw = lidarRaw(frame.points)
        self.dataFile.write(raw.tobytes())
        row = [frame.seq, frame.tHost, frame.tDevice, frame.nShots, len(raw), frame.status, self.points]
        self.points += len(raw)
        return row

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
