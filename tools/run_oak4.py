import argparse
import json
import sys
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mobius.config import loadConfig, recordingsDir
from mobius.detectors.stereo import StereoDetector, colorBox, imageTangents
from mobius.recorder import OAK4, Recorder
from mobius.sources.replay import findRecording, paceFrames, readMarkers, recordingSensor, replayFrames
from mobius.sources.samples import OAK4_SAMPLE_GLOB, oak4SampleFrames
from mobius.tracker import Tracker

VIEW_W = 960
BAR_PX = 28
SUMMARY_EVERY = 1.0
FPS_WINDOW_S = 1.0
FOV_WARN_DEG = 1.5
WINDOW = "oak4"
DETECTIONS_FILE = "detections.jsonl"
TOOLS = {"oakt": "tools/run_oakt.py", "mid40": "tools/run_mid40.py"}
TRACK_COLOR = (0, 255, 0)
LOOSE_COLOR = (255, 255, 255)
OTHER_COLOR = (150, 150, 150)
FONT = cv2.FONT_HERSHEY_SIMPLEX


def withoutStreams(frames, noNn, noDepth):
    for frame in frames:
        if frame is not None and noNn:
            frame.detections = None
        if frame is not None and noDepth:
            frame.depth = None
        yield frame


def openSource(args, config, info):
    version = None
    if args.replay:
        outDir = findRecording(args.replay, recordingsDir(config))
        if outDir is None:
            sys.exit(f"{args.replay} is not a recording folder (no meta.json there or in {recordingsDir(config)})")
        sensor = recordingSensor(outDir)
        if sensor != OAK4:
            sys.exit(f"{outDir} is a {sensor} recording, use {TOOLS.get(sensor, 'its own run tool')} for it")
        frames = replayFrames(outDir)
    elif args.samples:
        outDir = Path(args.samples)
        if (outDir / "samples").is_dir():
            outDir = outDir / "samples"
        if not any(outDir.glob(OAK4_SAMPLE_GLOB)):
            sys.exit(f"no {OAK4_SAMPLE_GLOB} files in {outDir}")
        frames = oak4SampleFrames(args.samples)
    else:
        from mobius.sources import oak4
        ip = args.ip or config["oak4"]["ip"]
        print(f"connecting to {ip or 'the OAK 4 found by discovery'} ...")
        frames = oak4.oak4Frames(config["oak4"], ip, useNn=not args.noNn, useDepth=not args.noDepth,
                                 yieldIdle=True, info=info)
        return frames, None, oak4.depthaiVersion()
    if args.paced:
        frames = paceFrames(frames)
    if args.noNn or args.noDepth:
        frames = withoutStreams(frames, args.noNn, args.noDepth)
    return frames, outDir, version


def fetchModel(config):
    from mobius.sources import oak4
    for path in oak4.localModels(config["oak4"]):
        print(f"on this PC: {path}")
    try:
        print(f"from the model zoo: {oak4.fetchModel()}")
    except Exception as e:
        print(f"could not download from the model zoo ({e})")
    archives = oak4.loadArchives(config["oak4"], print)
    for path, archive in archives:
        width, height = archive.getInputSize()
        print(f"loads: {path.name}, input {width}x{height}, {len(oak4.modelClasses(archive))} classes")
    if not archives:
        sys.exit("no model archive is usable, the OAK 4 will run without its person detector")
    print(f"the OAK 4 will try them in this order, starting with {archives[0][0].name}")


def drawBox(view, box, scale, color, label):
    x1, y1, x2, y2 = (int(round(v * scale)) for v in box)
    cv2.rectangle(view, (x1, y1), (x2, y2), color, 1)
    cv2.putText(view, label, (x1, max(y1 - 6, 12)), FONT, 0.5, color, 1)


# The color image with a box on every person the detector kept: white, or green with the
# track id once it is tracked. What the camera's network found and the detector did not
# keep (other classes, low confidence) is grey.
def render(frame, detections, info, fps):
    h, w = frame.color.shape[:2]
    scale = VIEW_W / w
    view = cv2.resize(frame.color, (VIEW_W, int(round(h * scale))), interpolation=cv2.INTER_AREA)
    kept = {(d.extra["label"], d.extra["confidence"]) for d in detections}
    for d in frame.detections or []:
        if (d["label"], d["confidence"]) not in kept:
            drawBox(view, colorBox(d["box"], frame.nnSize, w, h), scale, OTHER_COLOR, f"{d['label']} {d['confidence']:.2f}")
    for det in detections:
        x, y, bw, bh = det.extra["boxPx"]
        label = f"{det.extra['label']} {det.score:.2f}"
        label += "  no range" if det.rangeM is None else f"  {det.rangeM:.1f} m"
        if det.trackId is not None:
            label += f"  #{det.trackId}"
        drawBox(view, (x, y, x + bw, y + bh), scale, LOOSE_COLOR if det.trackId is None else TRACK_COLOR, label)
    nn = "off" if info["camera"] is None else str(info["camera"])
    depth = "off" if info["depthAgeS"] is None else f"{info['depthAgeS'] * 1000:.0f} ms old"
    text = f"{fps:.1f} fps  nn boxes {nn}  depth {depth}  {len(detections)} det"
    view = cv2.copyMakeBorder(view, BAR_PX, 0, 0, 0, cv2.BORDER_CONSTANT, value=(0, 0, 0))
    cv2.putText(view, text, (8, BAR_PX - 9), FONT, 0.55, LOOSE_COLOR, 1)
    return view


def frameLine(frame, detections, info):
    return json.dumps({"seq": frame.seq, "tHost": frame.tHost, "tDevice": frame.tDevice, "tDepth": frame.tDepth,
                       "tDet": frame.tDet, **info, "detections": [d.toDict() for d in detections]})


class Summary:
    def __init__(self):
        self.tFirst = None
        self.total = {"frames": 0, "dropped": 0, "depth": 0, "nn": 0, "detections": 0, "ranged": 0}
        self.lastSeq = None
        self.tLast = None
        self.reset(None)

    def reset(self, tStart):
        self.tStart = tStart
        self.frames = 0
        self.depth = 0
        self.nn = 0
        self.people = 0
        self.detections = 0
        self.trackIds = set()
        self.best = None

    def add(self, frame, detections, info):
        if self.tFirst is None:
            self.tFirst = frame.tHost
            self.tStart = frame.tHost
        line = None
        if frame.tHost - self.tStart >= SUMMARY_EVERY:
            line = self.line(frame.tHost)
            self.reset(frame.tHost)
        if self.lastSeq is not None and frame.seq > self.lastSeq + 1:
            self.total["dropped"] += frame.seq - self.lastSeq - 1
        self.lastSeq = frame.seq
        self.tLast = frame.tHost
        hasDepth = 0 if frame.depth is None else 1
        hasNn = 0 if frame.detections is None else 1
        ranged = sum(1 for d in detections if d.rangeM is not None)
        self.frames += 1
        self.depth += hasDepth
        self.nn += hasNn
        self.people += info["people"]
        self.detections += len(detections)
        for key, value in (("frames", 1), ("depth", hasDepth), ("nn", hasNn), ("detections", len(detections)),
                           ("ranged", ranged)):
            self.total[key] += value
        self.trackIds.update(d.trackId for d in detections if d.trackId is not None)
        if detections and (self.best is None or detections[0].score > self.best.score):
            self.best = detections[0]
        return line

    def line(self, tEnd):
        if not self.frames:
            return None
        span = tEnd - self.tStart
        fps = f"{self.frames / span:5.1f} fps" if span > 0 else "    - fps"
        text = (f"t {self.tStart - self.tFirst:7.1f} s  frames {self.frames:3d}  {fps}  depth {self.depth:3d}  "
                f"nn {self.nn:3d}  people/frame {self.people / self.frames:4.1f}  "
                f"det/frame {self.detections / self.frames:4.1f}  tracks {len(self.trackIds):2d}")
        if self.best is not None:
            b = self.best
            where = "no range" if b.rangeM is None else f"{b.rangeM:6.2f} m"
            text += f"  best az {b.azDeg:+6.1f} el {b.elDeg:+6.1f}  {where}  conf {b.score:.2f}"
        return text


def cameraLine(info):
    size = "x".join(str(v) for v in info["nnSize"]) if info.get("nnSize") else "-"
    return (f"camera: {info.get('deviceName')} at {info.get('address')}, streams {' + '.join(info.get('streams', []))}, "
            f"model {info.get('model') or 'none'} ({size})")


# What the camera said about its own images, next to what the bearing maths assumes.
def fovLines(info, colorSize):
    lines = []
    described = info.get("streamInfo", {})
    for name, size in (("color", colorSize), ("nn", info.get("nnSize"))):
        d = described.get(name, {})
        if not size or not d.get("transformHFov"):
            continue
        assumed = [2 * float(np.degrees(np.arctan(t))) for t in imageTangents(size)]
        line = (f"{name}: camera says {d['transformHFov']:.1f} x {d['transformVFov']:.1f} deg, "
                f"the bearings assume {assumed[0]:.1f} x {assumed[1]:.1f} deg")
        if abs(d["transformHFov"] - assumed[0]) > FOV_WARN_DEG or abs(d["transformVFov"] - assumed[1]) > FOV_WARN_DEG:
            line += "  <-- DIFFERENT, bearings and boxes may be off, send this line back"
        lines.append(line)
    return lines


def askMarker(recorder, tHost):
    if recorder is None:
        print("not recording, marker ignored (start with --record <name>)")
        return
    note = input(f"marker at tHost {tHost:.3f}, note (frames are dropped if this takes more than 3 s): ").strip()
    recorder.addMarker(tHost, note)
    print(f"marker saved: {note}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--replay", help="OAK 4 recording to replay instead of the live camera: a folder path, "
                                     "or a folder name inside the recordingsDir from the config")
    ap.add_argument("--samples", help="survey folder (or its samples folder) to run on instead of the live camera")
    ap.add_argument("--paced", action="store_true", help="play --replay or --samples at the recorded speed")
    ap.add_argument("--ip", help="OAK 4 address, default from config, found by discovery when that is null")
    ap.add_argument("--record", metavar="NAME", help="save a recording to NAME_<timestamp> in the recordingsDir from the config")
    ap.add_argument("--out", help=f"where to write {DETECTIONS_FILE}, default next to the recording")
    ap.add_argument("--show", action="store_true", help="open the color window with boxes and ranges (q quits, m adds a marker)")
    ap.add_argument("--noShow", action="store_true", help="no window, print a summary every second (the default)")
    ap.add_argument("--noNn", action="store_true", help="run without the person detector on the camera")
    ap.add_argument("--noDepth", action="store_true", help="run without the stereo depth stream")
    ap.add_argument("--seconds", type=float, help="stop by itself this many seconds after the first frame")
    ap.add_argument("--note", help="marker text written at the start of the recording, needs --record")
    ap.add_argument("--fetchModel", action="store_true", help="download and check the person detector model, then exit")
    args = ap.parse_args()
    if args.replay and args.samples:
        ap.error("use --replay or --samples, not both")
    if args.show and args.noShow:
        ap.error("use --show or --noShow, not both")
    if args.note and not args.record:
        ap.error("--note needs --record")

    config = loadConfig()
    if args.fetchModel:
        fetchModel(config)
        return
    detector = StereoDetector(config["stereo"])
    tracker = Tracker(config["tracker"])
    info = {}
    frames, outDir, version = openSource(args, config, info)
    live = not (args.replay or args.samples)
    markers = deque(sorted(readMarkers(outDir))) if args.replay else deque()

    recorder = Recorder(args.record, config, sensor=OAK4, depthaiVersion=version, camera=info) if args.record else None
    if recorder:
        outDir = recorder.folder
        print(f"recording to {recorder.folder} (created when the first frame arrives)")
    outPath = Path(args.out) if args.out else (outDir / DETECTIONS_FILE if outDir else None)
    outFile = None
    print(f"detections go to {outPath}" if outPath else f"no {DETECTIONS_FILE} written (use --record or --out)")

    summary = Summary()
    recent = deque()
    failed = False
    tEnd = None
    colorSize = None
    try:
        for frame in frames:
            if frame is None:
                if tEnd is not None and time.monotonic() >= tEnd:
                    break
                continue
            if summary.tFirst is None:
                colorSize = (frame.color.shape[1], frame.color.shape[0])
                if live:
                    print(cameraLine(info))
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
                while frame.tHost - recent[0] > FPS_WINDOW_S:
                    recent.popleft()
                fps = (len(recent) - 1) / (recent[-1] - recent[0]) if len(recent) > 1 else 0.0
                cv2.imshow(WINDOW, render(frame, detections, detector.info, fps))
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
        print(f"camera error: {e}")
    finally:
        # the recording is finished first, so nothing the camera does while closing can cost it
        if recorder:
            recorder.close()
        if outFile:
            outFile.close()
        frames.close()
        if args.show:
            cv2.destroyAllWindows()

    if not args.show and summary.lastSeq is not None:
        line = summary.line(summary.tStart + SUMMARY_EVERY)
        if line:
            print(line)
    for line in fovLines(info, colorSize):
        print(line)
    t = summary.total
    print(f"done: {t['frames']} frames, {t['dropped']} dropped, {t['depth']} with depth, {t['nn']} with nn results, "
          f"{t['detections']} detections, {t['ranged']} with a range")
    if recorder and recorder.started:
        span = summary.tLast - summary.tFirst if summary.total["frames"] > 1 else None
        rate = f", {recorder.bytes / 1e6 / span:.1f} MB/s" if span else ""
        print(f"recorded {recorder.count} frames ({recorder.depthFrames} with depth), {recorder.bytes / 1e6:.1f} MB{rate}, "
              f"{recorder.dropped} left out by the recorder")
        if recorder.error is not None:
            failed = True
            print(f"recording error: {recorder.error}")
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
