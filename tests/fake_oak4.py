import time
from datetime import timedelta
from pathlib import Path
from unittest import mock

import depthai as dai
import numpy as np

from mobius.sources import oak4

FRAME_S = 0.1
T0_DEVICE = 100.0
NN_SIZE = (512, 384)
LABELS = ["person", "bicycle", "car"]
PERSON_BOX = [0.45, 0.3, 0.55, 0.7]


# The messages are real depthai objects made on the PC, so the source's getters run against
# the installed depthai. Color is BGR here (the camera sends NV12) to keep pixels exact.
def colorMsg(i, shape=(108, 192)):
    image = np.full((*shape, 3), i % 256, np.uint8)
    image[:, :, 1] = np.arange(shape[1], dtype=np.uint8)
    msg = dai.ImgFrame()
    msg.setCvFrame(image, dai.ImgFrame.Type.BGR888i)
    msg.setSequenceNum(i)
    msg.setTimestampDevice(timedelta(seconds=T0_DEVICE + i * FRAME_S))
    return msg


def depthImage(i, shape=(80, 128)):
    return ((np.arange(shape[0] * shape[1]).reshape(shape) * 7 + i * 100) % 20000).astype(np.uint16)


def depthMsg(i, shape=(80, 128)):
    msg = dai.ImgFrame()
    msg.setFrame(depthImage(i, shape))
    msg.setType(dai.ImgFrame.Type.RAW16)
    msg.setWidth(shape[1])
    msg.setHeight(shape[0])
    msg.setSequenceNum(1000 + i)
    msg.setTimestampDevice(timedelta(seconds=T0_DEVICE + i * FRAME_S + 0.004))
    return msg


def detMsg(i, boxes=None):
    msg = dai.ImgDetections()
    dets = []
    for label, confidence, box in ([(0, 0.8, PERSON_BOX), (2, 0.4, [0.1, 0.1, 0.2, 0.2])] if boxes is None else boxes):
        d = dai.ImgDetection()
        d.label, d.confidence = label, confidence
        d.xmin, d.ymin, d.xmax, d.ymax = box
        dets.append(d)
    msg.detections = dets
    msg.setSequenceNum(i)
    msg.setTimestampDevice(timedelta(seconds=T0_DEVICE + i * FRAME_S))
    return msg


class FakeArchive:
    def __init__(self, size=NN_SIZE):
        self.size = size

    def getInputSize(self):
        return self.size

    def getConfigV1(self):
        head = mock.Mock()
        head.metadata.classes = LABELS
        config = mock.Mock()
        config.model.heads = [head]
        return config


class FakeQueue:
    def __init__(self, camera, name, items):
        self.camera = camera
        self.name = name
        self.items = list(items)

    def tryGetAll(self):
        if self.name == "color" and self.camera.built & self.camera.quietWith:
            return []
        now = time.monotonic() - self.camera.tStart
        out = [msg for t, msg in self.items if t <= now]
        self.items = self.items[len(out):]
        return out


# Stands in for the device and the pipeline. scripts maps a stream name to a list of
# (seconds after start, message). failStart: streams that make start() raise. failBuild:
# streams whose node set-up raises. quietWith: streams that make the color stream stay silent. The nodes are mocks with the real depthai classes as
# their spec, so a method name the installed depthai does not have fails the test.
class FakeCamera:
    def __init__(self, scripts, failStart=(), failBuild=(), stopAfterS=None, quietWith=()):
        self.scripts = scripts
        self.quietWith = set(quietWith)
        self.failStart = set(failStart)
        self.failBuild = set(failBuild)
        self.stopAfterS = stopAfterS
        self.connects = 0
        self.closes = 0
        self.starts = []
        self.created = []
        self.calls = {}
        self.built = set()
        self.tStart = None

    # the device side
    def getDeviceName(self):
        return "OAK-4-FAKE"

    def getProductName(self):
        return "OAK-4-FAKE-FF"

    def getDeviceId(self):
        return "1234"

    def getPlatformAsString(self):
        return "RVC4"

    def close(self):
        self.closes += 1

    # the pipeline side
    def __enter__(self):
        self.built = set()
        self.created = []
        return self

    def __exit__(self, *exc):
        return False

    def output(self, name):
        out = mock.Mock(spec=dai.Node.Output)

        def createOutputQueue(maxSize=16, blocking=False):
            self.built.add(name)
            return FakeQueue(self, name, self.scripts.get(name, []))
        out.createOutputQueue.side_effect = createOutputQueue
        return out

    def create(self, cls):
        self.created.append(cls.__name__)
        node = mock.Mock(spec=cls)
        self.calls.setdefault(cls.__name__, []).append(node)
        if cls is dai.node.Camera:
            node.build.return_value = node
            node.requestOutput.return_value = self.output("color")
            node.requestFullResolutionOutput.return_value = mock.Mock(spec=dai.Node.Output)
        elif cls is dai.node.StereoDepth:
            if "depth" in self.failBuild:
                node.setSubpixel.side_effect = RuntimeError("stereo said no")
            node.left, node.right = mock.Mock(spec=dai.Node.Input), mock.Mock(spec=dai.Node.Input)
            node.depth = self.output("depth")
        elif cls is dai.node.DetectionNetwork:
            if "nn" in self.failBuild:
                node.build.side_effect = RuntimeError("model does not fit this camera")
            node.build.return_value = node
            node.out = self.output("nn")
        return node

    def start(self):
        self.starts.append(sorted(self.built))
        if self.built & self.failStart:
            raise RuntimeError(f"device refused the pipeline with {sorted(self.built & self.failStart)}")
        self.tStart = time.monotonic()

    def isRunning(self):
        return self.stopAfterS is None or time.monotonic() - self.tStart < self.stopAfterS


# count frames of every stream; hostGapS is how fast the fake hands them out
def scripts(count, hostGapS=0.005, nnLateS=0.0, streams=("color", "depth", "nn"), boxes=None):
    makers = {"color": colorMsg, "depth": depthMsg, "nn": lambda i: detMsg(i, boxes)}
    late = {"nn": nnLateS}
    return {name: [(i * hostGapS + late.get(name, 0.0), makers[name](i)) for i in range(count)] for name in streams}


# Puts the fake camera behind the source's three doors to depthai: the model archives, the
# connection and the pipeline.
def install(monkeypatch, camera, archives=1):
    models = [(Path(f"fake_model_{i}.rvc4.tar.xz"), FakeArchive()) for i in range(archives)]
    said = []

    def connectDevice(ip, stop, say, tries=1):
        camera.connects += 1
        return camera, ip or "169.254.7.7"

    monkeypatch.setattr(oak4, "loadArchives", lambda settings, say: models)
    monkeypatch.setattr(oak4, "connectDevice", connectDevice)
    monkeypatch.setattr(oak4, "openPipeline", lambda device: device)
    return said
