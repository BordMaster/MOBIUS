import queue
import threading
import time
from collections import deque
from pathlib import Path

import depthai as dai

from mobius import specs
from mobius.config import REPO_DIR
from mobius.sources.frame import Oak4Frame

# The connection and pipeline lines (discovery, Device, the Camera outputs, the StereoDepth
# settings, the message getters) follow tools/surveys/oak4_survey.py, which ran on the
# camera. The DetectionNetwork part is new. None of this file has run on the camera.
FPS = 10
COLOR_SIZE = (specs.OAK4_COLOR_WIDTH, specs.OAK4_COLOR_HEIGHT)
MODEL_SLUG = "luxonis/yolov6-nano:r2-coco-512x288"
MODEL_PLATFORM = "RVC4"
MODEL_GLOB = "*.rvc4.tar.xz"
MODEL_NAME = "yolov6"
CACHE_NAME = ".depthai_cached_models"
MODEL_CACHE = REPO_DIR / CACHE_NAME
YEAR1_DIR = REPO_DIR / "Year_1_Code"

QUEUE_SIZE = 8
OUT_QUEUE = 30
KEEP_DEPTH = 4
KEEP_NN = 8
POLL_SLEEP = 0.002
WAIT_STEP = 0.2
JOIN_TIMEOUT = 5.0
DISCOVER_TRIES = 5
DISCOVER_WAIT_S = 1.0
RECONNECT_TRIES = 5
RECONNECT_WAIT_S = 2.0
FIRST_FRAME_S = 30.0
NO_FRAMES_S = 5.0
MATCH_WAIT_S = 0.3
START_WAIT_S = 5.0
SILENT_S = 2.0
STAMP_SLACK_S = 0.001

SETUP_HINT = ("Check power, that the PC Ethernet port has a 169.254.x.x address (mask 255.255.0.0), that "
              "OAK Viewer is closed, and that the firewall lets python through (UDP 11491, TCP 11490).")
FRAME_GETTERS = ["getWidth", "getHeight", "getType", "getInstanceNum", "getSourceWidth", "getSourceHeight",
                 "getSourceHFov", "getSourceVFov"]


# The camera took the pipeline but never sent a color frame. With optional streams on, that
# is treated like a failed start and the next plan is tried.
class StartError(RuntimeError):
    pass


def depthaiVersion():
    return dai.__version__


def secs(td):
    try:
        return round(td.total_seconds(), 6)
    except Exception:
        return None


def safe(fn):
    try:
        return fn()
    except Exception as e:
        return f"unavailable ({e})"


# Archives that load without the internet: the one last year's code used, then whatever
# --fetchModel put in the repo's own cache. A modelPath in the config replaces both.
def localModels(settings):
    if settings.get("modelPath"):
        return [Path(settings["modelPath"]).expanduser()]
    found = []
    for root in (YEAR1_DIR, MODEL_CACHE):
        if root.is_dir():
            found += sorted(p for p in root.rglob(MODEL_GLOB)
                            if CACHE_NAME in p.parts and MODEL_NAME in p.name.lower())
    return found


# Downloads the model from the Luxonis model zoo into the repo's cache. Needs the internet.
def fetchModel():
    description = dai.NNModelDescription(MODEL_SLUG, platform=MODEL_PLATFORM)
    return Path(dai.getModelFromZoo(description, useCached=True, cacheDirectory=str(MODEL_CACHE),
                                    progressFormat="none"))


def modelClasses(archive):
    try:
        return list(archive.getConfigV1().model.heads[0].metadata.classes)
    except Exception:
        return []


def loadArchives(settings, say):
    paths = localModels(settings)
    if not paths:
        say("nn: no model archive on this PC, asking the Luxonis model zoo (needs the internet) ...")
        try:
            paths = [fetchModel()]
        except Exception as e:
            say(f"nn off: could not download the model ({e}). Run tools/run_oak4.py --fetchModel while online.")
            return []
    archives = []
    for path in paths:
        try:
            archives.append((path, dai.NNArchive(str(path))))
        except Exception as e:
            say(f"nn: could not load {path}: {e}")
    if not archives:
        say("nn off: no model archive could be loaded")
    return archives


# What to try, in order, until the camera starts: every model with depth, then no network,
# then the same without depth. Color is always on.
def startPlans(archives, useDepth):
    plans = [(model, useDepth) for model in archives] + [(None, useDepth)]
    if useDepth:
        plans += [(model, False) for model in archives[:1]] + [(None, False)]
    return plans


def planName(model, useDepth):
    parts = ["color"] + (["depth"] if useDepth else []) + ([f"nn ({model[0].name})"] if model else [])
    return " + ".join(parts)


def findCamera(stop):
    found = []
    for _ in range(DISCOVER_TRIES):
        found = dai.Device.getAllAvailableDevices()
        rvc4 = [d for d in found if d.platform == dai.XLinkPlatform.X_LINK_RVC4]
        if rvc4:
            return rvc4[0].name
        if stop.wait(DISCOVER_WAIT_S):
            break
    seen = ", ".join(f"{d.name} ({str(d.platform).split('.')[-1]})" for d in found)
    raise RuntimeError("no OAK 4 found by discovery" + (f", depthai only sees {seen}" if seen else "")
                       + ". " + SETUP_HINT)


# An address that does not answer is not the end: the camera's link-local address changes,
# so discovery is tried next.
def connectDevice(ip, stop, say, tries=1):
    error = RuntimeError("stopped before the OAK 4 was connected")
    for attempt in range(tries):
        if attempt and stop.wait(RECONNECT_WAIT_S):
            break
        if ip:
            try:
                return dai.Device(dai.DeviceInfo(ip)), ip
            except Exception as e:
                say(f"could not connect to the OAK 4 at {ip} ({e}), looking for it by discovery")
                ip = None
        try:
            name = findCamera(stop)
        except RuntimeError as e:
            error = e
            continue
        try:
            return dai.Device(dai.DeviceInfo(name)), name
        except Exception as e:
            error = RuntimeError(f"found the OAK 4 at {name} but could not connect: {e}. "
                                 "Close OAK Viewer and anything else that uses the camera.")
    raise error


def openPipeline(device):
    return dai.Pipeline(device)


def closeQuietly(device):
    try:
        device.close()
    except Exception:
        pass


def describeDevice(device, name, info):
    info["address"] = name
    info["deviceName"] = safe(device.getDeviceName)
    info["productName"] = safe(device.getProductName)
    info["deviceId"] = safe(device.getDeviceId)
    info["platform"] = safe(device.getPlatformAsString)


# Color is required. Depth and the network are each set up inside their own try, so a
# failure there costs that stream only.
def buildPipeline(pipeline, model, useDepth, settings, say, info):
    queues = {}
    cam = pipeline.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_A)
    colorOut = cam.requestOutput(COLOR_SIZE, dai.ImgFrame.Type.NV12, fps=FPS)
    queues["color"] = colorOut.createOutputQueue(maxSize=QUEUE_SIZE, blocking=False)

    if useDepth:
        try:
            left = pipeline.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_B)
            right = pipeline.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_C)
            stereo = pipeline.create(dai.node.StereoDepth)
            left.requestFullResolutionOutput(fps=FPS).link(stereo.left)
            right.requestFullResolutionOutput(fps=FPS).link(stereo.right)
            stereo.setRectification(True)
            stereo.setLeftRightCheck(True)
            stereo.setSubpixel(True)
            queues["depth"] = stereo.depth.createOutputQueue(maxSize=QUEUE_SIZE, blocking=False)
        except Exception as e:
            say(f"depth off: could not set up the stereo pair ({e})")

    info.update({"model": None, "nnSize": None, "labels": []})
    if model is not None:
        path, archive = model
        try:
            det = pipeline.create(dai.node.DetectionNetwork).build(cam, archive, fps=FPS)
            det.setConfidenceThreshold(settings["nnConfidence"])
            queues["nn"] = det.out.createOutputQueue(maxSize=QUEUE_SIZE, blocking=False)
            info.update({"model": path.name, "nnSize": list(archive.getInputSize()), "labels": modelClasses(archive)})
        except Exception as e:
            say(f"nn off: could not set up the person detector ({e})")
    info["streams"] = list(queues)
    return queues


def drain(q):
    return [msg for msg in (q.tryGetAll() or []) if msg is not None]


def describeMessage(msg):
    out = {}
    for getter in FRAME_GETTERS:
        try:
            out[getter[3:]] = str(getattr(msg, getter)())
        except Exception:
            pass
    try:
        t = msg.getTransformation()
        out["transformSize"] = list(t.getSize())
        out["transformSourceSize"] = list(t.getSourceSize())
        out["transformHFov"] = round(float(t.getHFov()), 3)
        out["transformVFov"] = round(float(t.getVFov()), 3)
    except Exception:
        pass
    return out


def toDetections(msg, labels):
    out = []
    for d in msg.detections:
        label = getattr(d, "labelName", "") or (labels[d.label] if 0 <= d.label < len(labels) else str(d.label))
        out.append({"label": label, "confidence": round(float(d.confidence), 4),
                    "box": [round(float(v), 5) for v in (d.xmin, d.ymin, d.xmax, d.ymax)]})
    return out


# One of the two optional streams. It keeps the last few messages so a color frame can be
# given the one nearest in device time.
class Stream:
    def __init__(self, name, keep, every=1):
        self.name = name
        self.items = deque(maxlen=keep)
        self.every = max(1, int(every))
        self.count = 0
        self.lastStamp = None
        self.tLast = None
        self.silent = False

    def add(self, stamp, now, convert):
        self.lastStamp = stamp
        self.tLast = now
        self.silent = False
        if self.count % self.every == 0:
            self.items.append((stamp, convert()))
        self.count += 1

    # worth holding a color frame back for: it delivered lately, or the run just started
    def expected(self, now, tFirst):
        if self.tLast is None:
            return now - tFirst < START_WAIT_S
        return now - self.tLast < SILENT_S

    def caughtUp(self, stamp):
        return self.lastStamp is not None and self.lastStamp >= stamp - STAMP_SLACK_S

    def nearest(self, stamp, tolerance):
        best = min(self.items, key=lambda item: abs(item[0] - stamp), default=None)
        if best is None or abs(best[0] - stamp) > tolerance:
            return None, None
        return best


# Reads the queues and hands on one Oak4Frame per color frame. A color frame waits for the
# other streams to reach its device time, at most MATCH_WAIT_S, and never for a stream that
# has gone quiet, so a dead depth or network stream slows nothing down.
def pump(queues, isRunning, settings, info, out, stop, say):
    tolerance = 0.5 / FPS
    labels = info.get("labels") or []
    nnSize = tuple(info["nnSize"]) if info.get("nnSize") else None
    streams = {}
    if "depth" in queues:
        streams["depth"] = Stream("depth", KEEP_DEPTH, settings["depthEvery"])
    if "nn" in queues:
        streams["nn"] = Stream("nn", KEEP_NN)
    described = info.setdefault("streamInfo", {})
    info["dropped"] = 0
    pending = deque()
    badMessages = 0
    frames = 0
    tStart = time.monotonic()
    tFirst = None
    tLastColor = tStart

    while not stop.is_set():
        if not isRunning():
            raise (RuntimeError if frames else StartError)(
                f"the camera pipeline stopped by itself after {frames} frames. "
                "If it keeps happening, try --noNn or --noDepth.")
        now = time.monotonic()
        got = False
        for name, q in queues.items():
            for msg in drain(q):
                got = True
                try:
                    if name not in described:
                        described[name] = describeMessage(msg)
                    stamp = secs(msg.getTimestampDevice())
                    key = now if stamp is None else stamp
                    if name == "color":
                        pending.append((key, now, msg.getSequenceNum(), stamp, msg.getCvFrame()))
                        tFirst = now if tFirst is None else tFirst
                        tLastColor = now
                    elif name == "depth":
                        streams[name].add(key, now, msg.getFrame)
                    else:
                        streams[name].add(key, now, lambda: toDetections(msg, labels))
                except Exception as e:
                    badMessages += 1
                    if badMessages == 1:
                        say(f"{name}: could not read a message ({type(e).__name__}: {e})")

        for stream in streams.values():
            if tFirst is not None and not stream.silent and not stream.expected(now, tFirst):
                stream.silent = True
                say(f"{stream.name}: nothing received for {now - (stream.tLast or tFirst):.0f} s, "
                    "carrying on without it")

        while pending:
            key, tHost, seq, tDevice, color = pending[0]
            ready = all(s.caughtUp(key) or not s.expected(now, tFirst) for s in streams.values())
            if not ready and now - tHost < MATCH_WAIT_S:
                break
            pending.popleft()
            tDepth, depth = streams["depth"].nearest(key, tolerance) if "depth" in streams else (None, None)
            tDet, detections = streams["nn"].nearest(key, tolerance) if "nn" in streams else (None, None)
            frame = Oak4Frame(seq, tHost, tDevice, color, depth, detections, nnSize, tDepth, tDet)
            frames += 1
            try:
                out.put_nowait(frame)
            except queue.Full:
                info["dropped"] += 1
                if info["dropped"] == 1:
                    say("the program is not keeping up with the camera, frames are being dropped")

        if frames or pending:
            if now - tLastColor > NO_FRAMES_S:
                raise RuntimeError(f"no color frames from the camera for {now - tLastColor:.0f} s")
        elif now - tLastColor > FIRST_FRAME_S:
            raise StartError(f"no color frames from the camera in the first {now - tLastColor:.0f} s")
        if not got:
            time.sleep(POLL_SLEEP)


def putLast(out, item):
    while True:
        try:
            out.put_nowait(item)
            return
        except queue.Full:
            try:
                out.get_nowait()
            except queue.Empty:
                pass


# The camera is read on its own thread. If it does not start with everything that was asked
# for, the reader reconnects and tries the next plan with less.
def readLoop(ip, settings, useNn, useDepth, out, stop, say, info):
    try:
        archives = loadArchives(settings, say) if useNn else []
        plans = startPlans(archives, useDepth)
        for i, (model, depth) in enumerate(plans):
            if stop.is_set():
                return
            device, ip = connectDevice(ip, stop, say, tries=RECONNECT_TRIES if i else 1)
            started = False
            try:
                describeDevice(device, ip, info)
                with openPipeline(device) as pipeline:
                    queues = buildPipeline(pipeline, model, depth, settings, say, info)
                    pipeline.start()
                    started = True
                    pump(queues, pipeline.isRunning, settings, info, out, stop, say)
                return
            except Exception as e:
                if (started and not isinstance(e, StartError)) or i == len(plans) - 1:
                    raise
                say(f"the camera did not start with {planName(model, depth)}: {e}")
                say(f"trying again with {planName(*plans[i + 1])}")
                closeQuietly(device)
    except Exception as e:
        putLast(out, e)
    finally:
        putLast(out, None)


# settings is the "oak4" part of the config. info, when given, is filled in with what the
# camera turned out to be (address, streams, model, nnSize, what the first messages said).
# say gets the one-line notices: a stream that is off, a retry with less.
def oak4Frames(settings, ip=None, useNn=True, useDepth=True, yieldIdle=False, say=print, info=None):
    info = {} if info is None else info
    out = queue.Queue(maxsize=OUT_QUEUE)
    stop = threading.Event()
    args = (ip or settings.get("ip"), settings, useNn, useDepth, out, stop, say, info)
    thread = threading.Thread(target=readLoop, args=args, daemon=True)
    thread.start()
    try:
        while True:
            try:
                item = out.get(timeout=WAIT_STEP)
            except queue.Empty:
                if yieldIdle:
                    yield None
                continue
            if item is None:
                return
            if isinstance(item, Exception):
                raise item
            yield item
    finally:
        stop.set()
        thread.join(JOIN_TIMEOUT)
