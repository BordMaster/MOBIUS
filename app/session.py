import copy
import re
import time
from collections import deque
from pathlib import Path

from mobius.config import recordingsDir
from mobius.detectors.thermal import ThermalDetector
from mobius.recorder import Recorder
from mobius.sources.replay import Recording, findRecording, readMarkers
from mobius.sources.samples import sampleFrames
from mobius.tracker import Tracker

FPS_WINDOW_S = 1.0
LATE_RESET_S = 0.25
DEFAULT_RECORD_NAME = "oakt"
CAMERA_HINT = "Check power and the PC Ethernet address (169.254.x.x / 255.255.0.0), and close OAK Viewer."


class Result:
    def __init__(self, frame, detections, info, stats):
        self.frame = frame
        self.detections = detections
        self.info = info
        self.stats = stats


# No Qt in here. One thread at a time may use a session: the app hands it to a worker thread
# and only talks to it through that thread.
# A source is either a stream (frames arrive when they arrive: the live camera) or a clip
# (any frame can be fetched by number: a recording or the survey samples).
class ThermalSession:
    def __init__(self, config):
        self.config = copy.deepcopy(config)
        self.detector = ThermalDetector(self.config["thermal"])
        self.tracker = Tracker(self.config["tracker"])
        self.recorder = None
        self.speed = 1.0
        self.loop = False
        self.message = ""
        self.clear()

    def clear(self):
        self.kind = None
        self.label = ""
        self.stream = None
        self.clip = None
        self.markers = []
        self.depthaiVersion = None
        self.index = -1
        self.paused = False
        self.frame = None
        self.frames = 0
        self.invalid = 0
        self.resetTracking()

    def resetTracking(self):
        self.tracker = Tracker(self.config["tracker"])
        self.trackerBefore = None
        self.recent = deque()
        self.due = None

    def startLive(self, ip=None):
        from mobius.sources import oakt
        ip = ip or self.config["oakt"]["ip"]
        self.startStream(oakt.oaktFrames(ip, yieldIdle=True), "live", f"live {ip}")
        self.depthaiVersion = oakt.depthaiVersion()

    def startReplay(self, folder):
        found = findRecording(folder, recordingsDir(self.config))
        if found is None:
            raise ValueError(f"{folder} is not a recording folder (no meta.json)")
        self.startClip(Recording(found), "replay", f"replay {found.name}")
        self.markers = sorted(readMarkers(found))

    def startSamples(self, folder):
        folder = Path(folder)
        name = folder.parent.name if folder.name == "samples" else folder.name
        self.startClip(list(sampleFrames(folder)), "samples", f"samples {name}")

    def startStream(self, frames, kind="stream", label="stream"):
        self.stop()
        self.message = ""
        self.kind = kind
        self.label = label
        self.stream = frames

    def startClip(self, frames, kind="clip", label="clip"):
        if len(frames) == 0:
            raise ValueError(f"{label}: no frames found")
        self.stop()
        self.message = ""
        self.kind = kind
        self.label = label
        self.clip = frames

    def stop(self):
        self.stopRecording()
        for source in (self.stream, self.clip):
            if hasattr(source, "close"):
                source.close()
        self.clear()

    def close(self):
        self.stop()

    def running(self):
        return self.stream is not None or self.clip is not None

    def wantsStep(self):
        return self.stream is not None or (self.clip is not None and not self.paused)

    def delayS(self):
        if self.clip is None or self.due is None:
            return 0.0
        return max(0.0, self.due - time.monotonic())

    def step(self):
        if self.stream is not None:
            return self.stepStream()
        if self.clip is not None and not self.paused:
            return self.advance()
        return None

    def stepStream(self):
        try:
            frame = next(self.stream)
        except StopIteration:
            self.stop()
            self.message = "the source ended"
            return None
        except Exception as e:
            text = f"camera error: {e}. {CAMERA_HINT}" if self.kind == "live" else f"source error: {e}"
            self.stop()
            raise RuntimeError(text) from e
        if frame is None:
            return None
        return self.process(frame)

    def advance(self):
        index = self.index + 1
        if index >= len(self.clip):
            if not self.loop:
                self.paused = True
                return None
            index = 0
            self.resetTracking()
        return self.show(index)

    def show(self, index):
        frame = self.clip[index]
        self.index = index
        if self.speed is None or index + 1 >= len(self.clip):
            self.due = None
        else:
            now = time.monotonic()
            late = self.due is None or now - self.due > LATE_RESET_S
            self.due = (now if late else self.due) + (self.clip[index + 1].tHost - frame.tHost) / self.speed
        return self.process(frame)

    def process(self, frame):
        if self.recorder is not None:
            try:
                self.recorder.add(frame)
            except (OSError, ValueError) as e:
                self.recorder = None
                self.message = f"recording stopped: {e}"
        if self.clip is not None:
            self.trackerBefore = copy.deepcopy(self.tracker)
        self.frame = frame
        self.frames += 1
        detections = self.detect(frame)
        self.invalid += 0 if self.detector.info["valid"] else 1
        self.recent.append(frame.tHost)
        while frame.tHost - self.recent[0] > FPS_WINDOW_S:
            self.recent.popleft()
        return self.result(frame, detections)

    def detect(self, frame):
        return self.tracker.update(self.detector.detect(frame), frame.tHost)

    # Runs the detector again on the frame being shown, with the tracker put back to how it
    # was before that frame, so repeating it does not add hits to the tracks.
    def rerun(self):
        if self.clip is None or self.frame is None:
            return None
        self.tracker = copy.deepcopy(self.trackerBefore)
        self.tracker.settings = dict(self.config["tracker"])
        return self.result(self.frame, self.detect(self.frame))

    def result(self, frame, detections):
        span = self.recent[-1] - self.recent[0]
        passed = [note for tHost, note in self.markers if tHost <= frame.tHost]
        stats = {"source": self.label,
                 "fps": (len(self.recent) - 1) / span if span > 0 else 0.0,
                 "frames": self.frames,
                 "invalid": self.invalid,
                 "detections": len(detections),
                 "index": self.index,
                 "count": len(self.clip) if self.clip is not None else 0,
                 "recorded": self.recorder.count if self.recorder is not None else 0,
                 "marker": passed[-1] if passed else None}
        return Result(frame, detections, dict(self.detector.info), stats)

    def setSettings(self, thermal, tracker):
        self.detector = ThermalDetector({**self.config["thermal"], **thermal})
        self.config["thermal"] = dict(self.detector.settings)
        self.config["tracker"] = {**self.config["tracker"], **tracker}
        self.tracker.settings = dict(self.config["tracker"])
        if self.paused:
            return self.rerun()
        return None

    def setPaused(self, on):
        if self.clip is None:
            return
        if not on and self.index + 1 >= len(self.clip):
            self.index = -1
            self.resetTracking()
        self.paused = on
        self.due = None

    def stepOnce(self):
        if self.clip is None:
            return None
        self.paused = True
        self.due = None
        return self.advance()

    # Jumping breaks the frame-to-frame history, so the tracks start again from here.
    def seek(self, index):
        if self.clip is None:
            return None
        self.resetTracking()
        return self.show(min(max(int(index), 0), len(self.clip) - 1))

    def setSpeed(self, speed):
        self.speed = speed
        self.due = None

    def setLoop(self, on):
        self.loop = on

    def startRecording(self, name=""):
        if self.stream is None:
            raise ValueError("recording needs a running live source")
        if self.recorder is None:
            name = re.sub(r"[^\w.-]+", "_", name.strip()).strip("._") or DEFAULT_RECORD_NAME
            self.recorder = Recorder(name, copy.deepcopy(self.config), depthaiVersion=self.depthaiVersion)
            self.message = f"recording to {self.recorder.folder}"

    def stopRecording(self):
        if self.recorder is None:
            return
        recorder = self.recorder
        self.recorder = None
        recorder.close()
        if recorder.count:
            self.message = f"recording saved: {recorder.folder} ({recorder.count} frames)"
        else:
            self.message = "nothing recorded: no frame arrived while recording was on"

    def addMarker(self, tHost, note):
        if self.recorder is None:
            raise ValueError("not recording, marker ignored")
        self.recorder.addMarker(tHost, note)
        self.message = f"marker saved at {tHost:.3f}: {note}"

    def status(self):
        return {"running": self.running(),
                "kind": self.kind,
                "label": self.label,
                "count": len(self.clip) if self.clip is not None else 0,
                "paused": self.paused,
                "canRecord": self.stream is not None,
                "recording": self.recorder.folder.name if self.recorder is not None else None,
                "message": self.message}
