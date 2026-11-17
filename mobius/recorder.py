import csv
import json
import queue
import threading
from datetime import datetime
from pathlib import Path

import cv2

from mobius.config import recordingsDir
from mobius.sources.frame import LIDAR_POINT_DTYPE, lidarRaw

THERMAL = "oakt"
LIDAR = "mid40"
OAK4 = "oak4"
THERMAL_FILE = "thermal.f16"
POINTS_FILE = "points.bin"
COLOR_FILE = "color.mjpeg"
DEPTH_FILE = "depth.pngs"
FRAMES_FILE = "frames.csv"
META_FILE = "meta.json"
MARKERS_FILE = "markers.csv"
FRAME_DTYPE = "<f2"
THERMAL_COLUMNS = ["seq", "tHost", "tDevice"]
LIDAR_COLUMNS = ["seq", "tHost", "tDevice", "nShots", "nReturns", "status", "pointStart"]
OAK4_COLUMNS = ["seq", "tHost", "tDevice", "colorStart", "colorBytes", "depthStart", "depthBytes", "tDepth",
                "tDet", "detections"]
POINT_FORMAT = "x, y, z int32 mm then reflectivity uint8, little-endian, returns only"
COLOR_FORMAT = "JPEG images back to back, frames.csv has each one's start and length in bytes"
DEPTH_FORMAT = "16-bit PNG images back to back, mm, 0 = no value, frames.csv has each one's start and length"
DATA_FILES = {THERMAL: THERMAL_FILE, LIDAR: POINTS_FILE, OAK4: COLOR_FILE}
COLUMNS = {THERMAL: THERMAL_COLUMNS, LIDAR: LIDAR_COLUMNS, OAK4: OAK4_COLUMNS}
DEFAULT_JPEG_QUALITY = 85
PNG_LEVEL = 1
WRITE_QUEUE = 30
CLOSE_TIMEOUT_S = 60.0


# One recording folder per run, for any of the three sensors. Thermal frames go to
# thermal.f16, lidar slices to points.bin (returns only, as the sensor sends them), OAK 4
# color frames to color.mjpeg and its depth frames to depth.pngs. frames.csv has one row
# per frame or slice and says where each one's data starts in those files.
#
# OAK 4 frames are compressed and written by a thread of the recorder's own, so add()
# returns at once. When the disk can't keep up, the frame is left out and counted in
# dropped. A write error ends up in error and stops the writing. Both are in meta.json.
class Recorder:
    def __init__(self, name, config, sensor=THERMAL, depthaiVersion=None, root=None, camera=None):
        if sensor not in DATA_FILES:
            raise ValueError(f"no recording format for sensor {sensor!r}")
        now = datetime.now()
        root = recordingsDir(config) if root is None else Path(root)
        self.folder = root / f"{name}_{now:%Y%m%d_%H%M%S}"
        self.sensor = sensor
        self.count = 0
        self.points = 0
        self.depthFrames = 0
        self.bytes = 0
        self.dropped = 0
        self.error = None
        self.started = False
        self.earlyMarkers = []
        startTime = now.isoformat(timespec="seconds")
        if sensor == OAK4:
            self.quality = int(config.get("oak4", {}).get("jpegQuality", DEFAULT_JPEG_QUALITY))
            self.camera = {} if camera is None else camera
            self.meta = {"sensor": sensor, "colorFormat": COLOR_FORMAT, "depthFormat": DEPTH_FORMAT,
                         "jpegQuality": self.quality, "colorShape": None, "depthShape": None, "nnSize": None,
                         "startTime": startTime, "tHostStart": None, "frames": 0, "depthFrames": 0, "dropped": 0,
                         "bytes": 0, "error": None, "depthaiVersion": depthaiVersion, "camera": self.camera,
                         "config": config}
        elif sensor == LIDAR:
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
        self.dataFile = open(self.folder / DATA_FILES[self.sensor], "wb")
        self.framesFile = open(self.folder / FRAMES_FILE, "w", newline="")
        self.frames = csv.writer(self.framesFile)
        self.frames.writerow(COLUMNS[self.sensor])
        self.markersFile = open(self.folder / MARKERS_FILE, "w", newline="")
        self.markers = csv.writer(self.markersFile)
        self.markers.writerow(["tHost", "note"])
        self.markers.writerows(self.earlyMarkers)
        self.markersFile.flush()
        if self.sensor == OAK4:
            self.meta["colorShape"] = list(frame.color.shape)
            self.meta["nnSize"] = None if frame.nnSize is None else list(frame.nnSize)
            self.depthFile = open(self.folder / DEPTH_FILE, "wb")
            self.colorAt = 0
            self.depthAt = 0
            self.jobs = queue.Queue(maxsize=WRITE_QUEUE)
            self.writer = threading.Thread(target=self.writeLoop, daemon=True)
            self.writer.start()
        self.writeMeta()
        self.started = True

    def writeMeta(self):
        self.meta["frames"] = self.count
        if self.sensor == LIDAR:
            self.meta["points"] = self.points
        if self.sensor == OAK4:
            self.meta.update({"depthFrames": self.depthFrames, "dropped": self.dropped, "bytes": self.bytes,
                              "error": None if self.error is None else str(self.error)})
        (self.folder / META_FILE).write_text(json.dumps(self.meta, indent=2, default=str))

    def add(self, frame):
        if not self.started:
            self.start(frame)
        if self.sensor == OAK4:
            try:
                self.jobs.put_nowait(frame)
            except queue.Full:
                self.dropped += 1
            return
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

    # After a write error the loop keeps emptying the queue and counts the frames as
    # dropped, so add() and close() never wait on a disk that has stopped working.
    def writeLoop(self):
        while True:
            frame = self.jobs.get()
            if frame is None:
                return
            if self.error is not None:
                self.dropped += 1
                continue
            try:
                self.writeStereo(frame)
            except Exception as e:
                self.error = e
                self.dropped += 1

    def encode(self, ext, image, params):
        ok, data = cv2.imencode(ext, image, params)
        if not ok:
            raise ValueError(f"could not encode a {ext} image of shape {image.shape}")
        return data.tobytes()

    def writeStereo(self, frame):
        color = self.encode(".jpg", frame.color, [cv2.IMWRITE_JPEG_QUALITY, self.quality])
        depth = b""
        if frame.depth is not None:
            depth = self.encode(".png", frame.depth, [cv2.IMWRITE_PNG_COMPRESSION, PNG_LEVEL])
            if self.meta["depthShape"] is None:
                self.meta["depthShape"] = list(frame.depth.shape)
        detections = "" if frame.detections is None else json.dumps(frame.detections)
        self.dataFile.write(color)
        self.dataFile.flush()
        self.depthFile.write(depth)
        self.depthFile.flush()
        self.frames.writerow([frame.seq, frame.tHost, frame.tDevice, self.colorAt, len(color),
                              self.depthAt if depth else "", len(depth) if depth else "",
                              frame.tDepth if depth else "", frame.tDet, detections])
        self.framesFile.flush()
        self.colorAt += len(color)
        self.depthAt += len(depth)
        self.bytes = self.colorAt + self.depthAt
        self.depthFrames += 1 if depth else 0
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
        files = [self.dataFile, self.framesFile, self.markersFile]
        if self.sensor == OAK4:
            self.jobs.put(None)
            self.writer.join(CLOSE_TIMEOUT_S)
            files.append(self.depthFile)
        for f in files:
            f.close()
        self.writeMeta()
