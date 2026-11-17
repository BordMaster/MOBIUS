import argparse
import json
import sys
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mobius import specs
from mobius.config import loadConfig, recordingsDir
from mobius.detectors.lidar import LidarDetector
from mobius.geometry import xyzToBearing
from mobius.recorder import LIDAR, Recorder
from mobius.sources.replay import findRecording, paceFrames, readMarkers, recordingSensor, replayFrames
from mobius.sources.samples import LIDAR_SAMPLE_GLOB, lidarSampleFrames
from mobius.tracker import Tracker

VIEW_SIZE = 600
VIEW_HALF_DEG = 20.0
VIEW_RANGES_M = (5, 10, 20, 50, 100, 150, 300)
RINGS = 5
BAR_PX = 28
BOX_PAD_PX = 4
SUMMARY_EVERY = 1.0
RATE_WINDOW_S = 1.0
WINDOW = "mid40"
DETECTIONS_FILE = "detections.jsonl"
TOOLS = {"oakt": "tools/run_oakt.py", "oak4": "tools/run_oak4.py"}
TRACK_COLOR = (0, 255, 0)
LOOSE_COLOR = (255, 255, 255)
GRID_COLOR = (70, 70, 70)
FONT = cv2.FONT_HERSHEY_SIMPLEX


def openSource(args, config):
    if args.replay:
        outDir = findRecording(args.replay, recordingsDir(config))
        if outDir is None:
            sys.exit(f"{args.replay} is not a recording folder (no meta.json there or in {recordingsDir(config)})")
        sensor = recordingSensor(outDir)
        if sensor != LIDAR:
            sys.exit(f"{outDir} is a {sensor} recording, use {TOOLS.get(sensor, 'its own run tool')} for it")
        frames = replayFrames(outDir)
    elif args.samples:
        outDir = Path(args.samples)
        if (outDir / "samples").is_dir():
            outDir = outDir / "samples"
        if not any(outDir.glob(LIDAR_SAMPLE_GLOB)):
            sys.exit(f"no {LIDAR_SAMPLE_GLOB} files in {outDir}")
        frames = lidarSampleFrames(args.samples)
    else:
        from mobius.sources import mid40
        sensorIp = None if args.discover else (args.ip or config["mid40"]["sensorIp"])
        hostIp = args.hostIp or config["mid40"]["hostIp"]
        print(f"connecting to {sensorIp or 'the first sensor that broadcasts'} from {hostIp or 'any adapter'} ...")
        frames, outDir = mid40.mid40Frames(sensorIp, hostIp, config["mid40"]["sliceS"], yieldIdle=True), None
    if args.paced and (args.replay or args.samples):
        frames = paceFrames(frames)
    return frames, outDir


def rangeColors(r):
    near, far = np.percentile(r, [1, 99])
    norm = 0.25 + 0.75 * np.clip((far - r) / max(far - near, 1e-3), 0, 1)
    return cv2.applyColorMap((norm * 255).astype(np.uint8).reshape(-1, 1), cv2.COLORMAP_INFERNO).reshape(-1, 3)


def drawPoints(img, u, v, colors):
    u, v = u.astype(np.int32), v.astype(np.int32)
    ok = (u >= 0) & (u < img.shape[1]) & (v >= 0) & (v < img.shape[0])
    img[v[ok], u[ok]] = colors[ok]


def drawBox(img, u0, v0, u1, v1, det, label):
    color = LOOSE_COLOR if det.trackId is None else TRACK_COLOR
    p0 = (int(min(u0, u1)) - BOX_PAD_PX, int(min(v0, v1)) - BOX_PAD_PX)
    p1 = (int(max(u0, u1)) + BOX_PAD_PX, int(max(v0, v1)) + BOX_PAD_PX)
    cv2.rectangle(img, p0, p1, color, 1)
    if label:
        cv2.putText(img, label, (p1[0] + 3, p0[1] + 10), FONT, 0.4, color, 1)


# looking out from the sensor: az to the right, el up, brighter = nearer
def frontView(cloud, colors, detections):
    size = VIEW_SIZE
    img = np.zeros((size, size, 3), np.uint8)
    c = size // 2
    pxPerDeg = (size - 1) / (2 * VIEW_HALF_DEG)
    cv2.circle(img, (c, c), int(specs.MID40_FOV_HALF_DEG * pxPerDeg), GRID_COLOR, 1)
    if len(cloud):
        az, el, _ = xyzToBearing(cloud[:, 0], cloud[:, 1], cloud[:, 2])
        drawPoints(img, c + az * pxPerDeg, c - el * pxPerDeg, colors)
    for det in detections:
        drawBox(img, c + (det.azDeg - det.widthDeg / 2) * pxPerDeg, c - (det.elDeg + det.heightDeg / 2) * pxPerDeg,
                c + (det.azDeg + det.widthDeg / 2) * pxPerDeg, c - (det.elDeg - det.heightDeg / 2) * pxPerDeg,
                det, None if det.trackId is None else str(det.trackId))
    cv2.putText(img, "front (az / el)", (8, 18), FONT, 0.5, LOOSE_COLOR, 1)
    return img


# from above: the sensor at the bottom middle, x forward is up, y left is left
def topView(cloud, colors, detections, viewRangeM):
    size = VIEW_SIZE
    img = np.zeros((size, size, 3), np.uint8)
    c = size // 2
    bottom = size - 1
    pxPerM = bottom / viewRangeM
    for i in range(1, RINGS + 1):
        ringM = viewRangeM * i / RINGS
        cv2.circle(img, (c, bottom), int(ringM * pxPerM), GRID_COLOR, 1)
        cv2.putText(img, f"{ringM:g} m", (c + 4, bottom - int(ringM * pxPerM) + 14), FONT, 0.4, GRID_COLOR, 1)
    side = np.tan(np.radians(specs.MID40_FOV_HALF_DEG)) * bottom
    for sign in (-1, 1):
        cv2.line(img, (c, bottom), (int(c + sign * side), 0), GRID_COLOR, 1)
    if len(cloud):
        drawPoints(img, c - cloud[:, 1] * pxPerM, bottom - cloud[:, 0] * pxPerM, colors)
    for det in detections:
        x, y, _ = det.extra["minM"]
        dx, dy, _ = det.extra["extentM"]
        label = f"{det.rangeM:.1f} m" if det.trackId is None else f"{det.rangeM:.1f} m #{det.trackId}"
        drawBox(img, c - (y + dy) * pxPerM, bottom - (x + dx) * pxPerM, c - y * pxPerM, bottom - x * pxPerM, det, label)
    cv2.putText(img, "top (x forward / y left)", (8, 18), FONT, 0.5, LOOSE_COLOR, 1)
    return img


def pickViewRange(cloud, asked):
    if asked:
        return asked
    farthest = float(cloud[:, 0].max()) if len(cloud) else 0.0
    return next((r for r in VIEW_RANGES_M if r >= farthest), VIEW_RANGES_M[-1])


def render(cloud, detections, info, rate, viewRangeM=None):
    colors = rangeColors(np.linalg.norm(cloud[:, :3], axis=1)) if len(cloud) else None
    view = np.hstack([frontView(cloud, colors, detections),
                      topView(cloud, colors, detections, pickViewRange(cloud, viewRangeM))])
    returns = "-" if info["returnFraction"] is None else f"{100 * info['returnFraction']:.1f} %"
    text = (f"returns {returns}  window {info['gatedPoints']} pts  groups {info['groups']}  "
            f"too big {info['droppedSize']}  {len(detections)} det  {rate:.1f} slices/s")
    view = cv2.copyMakeBorder(view, BAR_PX, 0, 0, 0, cv2.BORDER_CONSTANT, value=(0, 0, 0))
    cv2.putText(view, text, (8, BAR_PX - 9), FONT, 0.55, LOOSE_COLOR, 1)
    return view


def frameLine(frame, detections, info):
    return json.dumps({"seq": frame.seq, "tHost": frame.tHost, "tDevice": frame.tDevice, "status": frame.status,
                       **info, "detections": [d.toDict() for d in detections]})


class Summary:
    def __init__(self):
        self.tFirst = None
        self.total = {"slices": 0, "shots": 0, "returns": 0, "detections": 0}
        self.reset(None)

    def reset(self, tStart):
        self.tStart = tStart
        self.slices = 0
        self.shots = 0
        self.returns = 0
        self.shotsKnown = True
        self.detections = 0
        self.trackIds = set()
        self.best = None
        self.last = None

    def add(self, frame, detections, info):
        if self.tFirst is None:
            self.tFirst = frame.tHost
            self.tStart = frame.tHost
        line = None
        if frame.tHost - self.tStart >= SUMMARY_EVERY:
            line = self.line()
            self.reset(frame.tHost)
        self.slices += 1
        self.returns += frame.nReturns
        if frame.nShots is None:
            self.shotsKnown = False
        else:
            self.shots += frame.nShots
            self.total["shots"] += frame.nShots
        self.detections += len(detections)
        self.total["slices"] += 1
        self.total["returns"] += frame.nReturns
        self.total["detections"] += len(detections)
        self.trackIds.update(d.trackId for d in detections if d.trackId is not None)
        self.last = info
        if detections and (self.best is None or detections[0].extra["nPoints"] > self.best.extra["nPoints"]):
            self.best = detections[0]
        return line

    def line(self):
        if not self.slices:
            return None
        returns = f"{100 * self.returns / self.shots:5.1f} %" if self.shotsKnown and self.shots else "    - %"
        text = (f"t {self.tStart - self.tFirst:7.1f} s  slices {self.slices:3d}  returns {returns}  "
                f"window {self.last['gatedPoints']:6d} pts  groups {self.last['groups']:4d}  "
                f"too big {self.last['droppedSize']:3d}  det/slice {self.detections / self.slices:5.1f}  "
                f"tracks {len(self.trackIds):2d}")
        if self.best is not None:
            b = self.best
            text += (f"  best az {b.azDeg:+6.1f} el {b.elDeg:+6.1f}  {b.rangeM:6.2f} m  {b.extra['nPoints']:4d} pts  "
                     f"retro {b.extra['nRetro']}")
        return text


def askMarker(recorder, tHost):
    if recorder is None:
        print("not recording, marker ignored (start with --record <name>)")
        return
    note = input(f"marker at tHost {tHost:.3f}, note: ").strip()
    recorder.addMarker(tHost, note)
    print(f"marker saved: {note}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--replay", help="lidar recording to replay instead of the live sensor: a folder path, "
                                     "or a folder name inside the recordingsDir from the config")
    ap.add_argument("--samples", help="survey folder (or its samples folder) to run on instead of the live sensor")
    ap.add_argument("--paced", action="store_true", help="play --replay or --samples at the recorded speed")
    ap.add_argument("--ip", help="Mid-40 address, default from config")
    ap.add_argument("--hostIp", help="address of the PC Ethernet port the sensor is on, default from config")
    ap.add_argument("--discover", action="store_true", help="find the sensor by its broadcast instead of by address")
    ap.add_argument("--record", metavar="NAME", help="save a recording to NAME_<timestamp> in the recordingsDir from the config")
    ap.add_argument("--out", help=f"where to write {DETECTIONS_FILE}, default next to the recording")
    ap.add_argument("--show", action="store_true", help="open the front and top-down views (q quits, m adds a marker)")
    ap.add_argument("--noShow", action="store_true", help="no window, print a summary every second (the default)")
    ap.add_argument("--viewRangeM", type=float, help="range shown in the top-down view, default fits the points")
    ap.add_argument("--seconds", type=float, help="stop by itself this many seconds after the first slice")
    ap.add_argument("--note", help="marker text written at the start of the recording, needs --record")
    args = ap.parse_args()
    if args.replay and args.samples:
        ap.error("use --replay or --samples, not both")
    if args.show and args.noShow:
        ap.error("use --show or --noShow, not both")
    if args.note and not args.record:
        ap.error("--note needs --record")

    config = loadConfig()
    detector = LidarDetector(config["lidar"])
    tracker = Tracker(config["tracker"])
    frames, outDir = openSource(args, config)
    live = not (args.replay or args.samples)
    markers = deque(sorted(readMarkers(outDir))) if args.replay else deque()

    recorder = Recorder(args.record, config, sensor=LIDAR) if args.record else None
    if recorder:
        outDir = recorder.folder
        print(f"recording to {recorder.folder} (created when the first slice arrives)")
    outPath = Path(args.out) if args.out else (outDir / DETECTIONS_FILE if outDir else None)
    outFile = None
    print(f"detections go to {outPath}" if outPath else f"no {DETECTIONS_FILE} written (use --record or --out)")

    summary = Summary()
    recent = deque()
    failed = False
    tEnd = None
    try:
        for frame in frames:
            if frame is None:
                if tEnd is not None and time.monotonic() >= tEnd:
                    break
                continue
            if summary.tFirst is None:
                if args.seconds is not None:
                    tEnd = frame.tHost + args.seconds
                if args.note:
                    recorder.addMarker(frame.tHost, args.note)
                    print(f"marker saved: {args.note}")
            elif tEnd is not None and frame.tHost >= tEnd:
                break
            if recorder:
                recorder.add(frame)
            detections = tracker.update(detector.detect(frame), frame.tHost)
            if outPath:
                if outFile is None:
                    outFile = open(outPath, "w")
                outFile.write(frameLine(frame, detections, detector.info) + "\n")
            line = summary.add(frame, detections, detector.info)

            if args.show:
                recent.append(frame.tHost)
                while frame.tHost - recent[0] > RATE_WINDOW_S:
                    recent.popleft()
                rate = (len(recent) - 1) / (recent[-1] - recent[0]) if len(recent) > 1 else 0.0
                cv2.imshow(WINDOW, render(detector.cloud, detections, detector.info, rate, args.viewRangeM))
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                if key == ord("m"):
                    askMarker(recorder, time.monotonic() if live else frame.tHost)
            elif line:
                print(line)
            while markers and markers[0][0] <= frame.tHost:
                print(f"marker: {markers.popleft()[1]}")
    except KeyboardInterrupt:
        pass
    except RuntimeError as e:
        if not live:
            raise
        failed = True
        print(f"sensor error: {e}")
    finally:
        frames.close()
        if recorder:
            recorder.close()
        if outFile:
            outFile.close()
        if args.show:
            cv2.destroyAllWindows()

    if not args.show:
        line = summary.line()
        if line:
            print(line)
    t = summary.total
    returns = f", {100 * t['returns'] / t['shots']:.1f} % of shots returned" if t["shots"] else ""
    print(f"done: {t['slices']} slices, {t['returns']} returns{returns}, {t['detections']} detections")
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
