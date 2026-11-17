import argparse
import json
import sys
import time
from collections import deque
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mobius.config import loadConfig, recordingsDir
from mobius.detectors.thermal import ThermalDetector
from mobius.recorder import THERMAL, Recorder
from mobius.sources.replay import findRecording, paceFrames, readMarkers, recordingSensor, replayFrames
from mobius.sources.samples import sampleFrames
from mobius.tracker import Tracker

SCALE = 3
BAR_PX = 28
SUMMARY_EVERY = 1.0
FPS_WINDOW_S = 1.0
WINDOW = "oakt"
DETECTIONS_FILE = "detections.jsonl"
TOOLS = {"mid40": "tools/run_mid40.py", "oak4": "tools/run_oak4.py"}
TRACK_COLOR = (0, 255, 0)
LOOSE_COLOR = (255, 255, 255)
FONT = cv2.FONT_HERSHEY_SIMPLEX


def openSource(args, config):
    if args.replay:
        outDir = findRecording(args.replay, recordingsDir(config))
        if outDir is None:
            sys.exit(f"{args.replay} is not a recording folder (no meta.json there or in {recordingsDir(config)})")
        sensor = recordingSensor(outDir)
        if sensor != THERMAL:
            sys.exit(f"{outDir} is a {sensor} recording, use {TOOLS.get(sensor, 'its own run tool')} for it")
        frames, version = replayFrames(outDir), None
    elif args.samples:
        outDir = Path(args.samples)
        if (outDir / "samples").is_dir():
            outDir = outDir / "samples"
        if not any(outDir.glob("*_thermal.npy")):
            sys.exit(f"no *_thermal.npy files in {outDir}")
        frames, version = sampleFrames(args.samples), None
    else:
        from mobius.sources import oakt
        ip = args.ip or config["oakt"]["ip"]
        print(f"connecting to {ip} ...")
        frames, outDir, version = oakt.oaktFrames(ip, yieldIdle=True), None, oakt.depthaiVersion()
    if args.paced and (args.replay or args.samples):
        frames = paceFrames(frames)
    return frames, outDir, version


def render(frame, detections, info, fps):
    temps = frame.temps
    norm = cv2.normalize(temps, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)
    view = cv2.applyColorMap(norm, cv2.COLORMAP_INFERNO)
    view = cv2.resize(view, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_NEAREST)
    for det in detections:
        x, y, w, h = det.extra["boxPx"]
        color = LOOSE_COLOR if det.trackId is None else TRACK_COLOR
        cv2.rectangle(view, (x * SCALE - 2, y * SCALE - 2), ((x + w) * SCALE + 1, (y + h) * SCALE + 1), color, 1)
        if det.trackId is not None:
            cv2.putText(view, str(det.trackId), (x * SCALE - 2, max(y * SCALE - 6, 12)), FONT, 0.5, color, 1)
    text = f"min {temps.min():.1f} C  max {temps.max():.1f} C  {fps:.1f} fps  {len(detections)} det"
    if not info["valid"]:
        text += "  INVALID FRAME"
    view = cv2.copyMakeBorder(view, BAR_PX, 0, 0, 0, cv2.BORDER_CONSTANT, value=(0, 0, 0))
    cv2.putText(view, text, (8, BAR_PX - 9), FONT, 0.55, (255, 255, 255), 1)
    return view


def frameLine(frame, detections, info):
    return json.dumps({"seq": frame.seq, "tHost": frame.tHost, "tDevice": frame.tDevice, **info,
                       "detections": [d.toDict() for d in detections]})


class Summary:
    def __init__(self):
        self.tFirst = None
        self.total = {"frames": 0, "invalid": 0, "dropped": 0, "detections": 0}
        self.lastSeq = None
        self.reset(None)

    def reset(self, tStart):
        self.tStart = tStart
        self.frames = 0
        self.invalid = 0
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
        self.frames += 1
        self.invalid += 0 if info["valid"] else 1
        self.detections += len(detections)
        self.total["frames"] += 1
        self.total["invalid"] += 0 if info["valid"] else 1
        self.total["detections"] += len(detections)
        self.trackIds.update(d.trackId for d in detections if d.trackId is not None)
        if detections and (self.best is None or abs(detections[0].extra["peakDeltaC"]) > abs(self.best.extra["peakDeltaC"])):
            self.best = detections[0]
        return line

    def line(self, tEnd):
        if not self.frames:
            return None
        span = tEnd - self.tStart
        fps = f"{self.frames / span:5.1f} fps" if span > 0 else "    - fps"
        text = (f"t {self.tStart - self.tFirst:7.1f} s  frames {self.frames:3d}  {fps}  invalid {self.invalid:2d}  "
                f"det/frame {self.detections / self.frames:5.1f}  tracks {len(self.trackIds):2d}")
        if self.best is not None:
            b = self.best
            text += (f"  best az {b.azDeg:+6.1f} el {b.elDeg:+6.1f}  dT {b.extra['peakDeltaC']:+5.1f} C  "
                     f"{b.extra['areaPx']:3d} px  score {b.score:.2f}")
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
    ap.add_argument("--replay", help="recording to replay instead of the live camera: a folder path, "
                                     "or a folder name inside the recordingsDir from the config")
    ap.add_argument("--samples", help="survey folder (or its samples folder) to run on instead of the live camera")
    ap.add_argument("--paced", action="store_true", help="play --replay or --samples at the recorded speed")
    ap.add_argument("--ip", help="OAK-T address, default from config")
    ap.add_argument("--record", metavar="NAME", help="save a recording to NAME_<timestamp> in the recordingsDir from the config")
    ap.add_argument("--out", help=f"where to write {DETECTIONS_FILE}, default next to the recording")
    ap.add_argument("--show", action="store_true", help="open the thermal window (q quits, m adds a marker)")
    ap.add_argument("--noShow", action="store_true", help="no window, print a summary every second (the default)")
    ap.add_argument("--seconds", type=float, help="stop by itself this many seconds after the first frame")
    ap.add_argument("--note", help="marker text written at the start of the recording, needs --record")
    args = ap.parse_args()
    if args.replay and args.samples:
        ap.error("use --replay or --samples, not both")
    if args.show and args.noShow:
        ap.error("use --show or --noShow, not both")
    if args.note and not args.record:
        ap.error("--note needs --record")

    config = loadConfig()
    detector = ThermalDetector(config["thermal"])
    tracker = Tracker(config["tracker"])
    frames, outDir, version = openSource(args, config)
    live = not (args.replay or args.samples)
    markers = deque(sorted(readMarkers(outDir))) if args.replay else deque()

    recorder = Recorder(args.record, config, depthaiVersion=version) if args.record else None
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
        print("check power and the PC Ethernet address (169.254.x.x / 255.255.0.0), and close OAK Viewer")
    finally:
        frames.close()
        if recorder:
            recorder.close()
        if outFile:
            outFile.close()
        if args.show:
            cv2.destroyAllWindows()

    if not args.show and summary.lastSeq is not None:
        line = summary.line(summary.tStart + SUMMARY_EVERY)
        if line:
            print(line)
    t = summary.total
    print(f"done: {t['frames']} frames, {t['invalid']} invalid, {t['dropped']} dropped, {t['detections']} detections")
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
