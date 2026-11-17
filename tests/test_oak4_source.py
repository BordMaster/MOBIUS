import time
from types import SimpleNamespace

import numpy as np
import pytest

dai = pytest.importorskip("depthai")

from fake_oak4 import (FRAME_S, LABELS, NN_SIZE, PERSON_BOX, T0_DEVICE, FakeArchive, FakeCamera, colorMsg, depthImage,
                       depthMsg, detMsg, install, scripts)
from mobius import specs
from mobius.config import loadConfig
from mobius.sources import oak4

SETTINGS = loadConfig(localPath=None)["oak4"]

# No camera here. The fake camera hands the source real depthai messages and mock nodes whose
# spec is the installed depthai, so wrong getter and method names fail these tests. What the
# real camera does with the pipeline is not covered by any of this.


def take(frames, count, timeoutS=10.0):
    got = []
    tEnd = time.monotonic() + timeoutS
    for frame in frames:
        if frame is not None:
            got.append(frame)
        if len(got) >= count or time.monotonic() > tEnd:
            break
    frames.close()
    return got


def run(monkeypatch, camera, count, say=None, **kwargs):
    install(monkeypatch, camera, kwargs.pop("archives", 1))
    info = {}
    said = []
    frames = oak4.oak4Frames(SETTINGS, yieldIdle=True, say=said.append if say is None else say, info=info, **kwargs)
    return take(frames, count), info, said


def testFramesCarryColorDepthAndDetections(monkeypatch):
    camera = FakeCamera(scripts(10))
    frames, info, said = run(monkeypatch, camera, 10)
    assert [f.seq for f in frames] == list(range(10))
    assert [f.tDevice for f in frames] == [round(T0_DEVICE + i * FRAME_S, 6) for i in range(10)]
    assert all(b.tHost >= a.tHost for a, b in zip(frames, frames[1:]))
    for i, f in enumerate(frames):
        assert f.color.dtype == np.uint8 and np.array_equal(f.color, colorMsg(i).getCvFrame())
        assert f.nnSize == NN_SIZE and f.tDet == f.tDevice
        assert f.detections == [{"label": "person", "confidence": 0.8, "box": PERSON_BOX},
                                {"label": "car", "confidence": 0.4, "box": [0.1, 0.1, 0.2, 0.2]}]
    # the source hands on every second depth frame (depthEvery 2)
    assert [f.depth is not None for f in frames] == [True, False] * 5
    for i in range(0, 10, 2):
        assert frames[i].depth.dtype == np.uint16 and np.array_equal(frames[i].depth, depthImage(i))
        assert frames[i].tDepth == pytest.approx(frames[i].tDevice + 0.004)
    assert info["streams"] == ["color", "depth", "nn"] and info["nnSize"] == list(NN_SIZE)
    assert info["model"] == "fake_model_0.rvc4.tar.xz" and info["labels"] == LABELS
    assert info["deviceName"] == "OAK-4-FAKE" and info["address"] == "169.254.7.7"
    assert set(info["streamInfo"]) == {"color", "depth", "nn"} and info["streamInfo"]["color"]["Width"] == "192"
    assert said == [] and camera.connects == 1 and info["dropped"] == 0


def testPipelineAsksForTheStreamsTheSurveyUsed(monkeypatch):
    camera = FakeCamera(scripts(3))
    run(monkeypatch, camera, 3)
    assert camera.created == ["Camera", "Camera", "Camera", "StereoDepth", "DetectionNetwork"]
    color, left, right = camera.calls["Camera"]
    color.build.assert_called_once_with(dai.CameraBoardSocket.CAM_A)
    color.requestOutput.assert_called_once_with((1920, 1080), dai.ImgFrame.Type.NV12, fps=10)
    left.build.assert_called_once_with(dai.CameraBoardSocket.CAM_B)
    right.build.assert_called_once_with(dai.CameraBoardSocket.CAM_C)
    left.requestFullResolutionOutput.assert_called_once_with(fps=10)
    stereo = camera.calls["StereoDepth"][0]
    for setter in (stereo.setRectification, stereo.setLeftRightCheck, stereo.setSubpixel):
        setter.assert_called_once_with(True)
    det = camera.calls["DetectionNetwork"][0]
    assert det.build.call_args.args[0] is color and det.build.call_args.kwargs == {"fps": 10}
    det.setConfidenceThreshold.assert_called_once_with(SETTINGS["nnConfidence"])


def testNamesUsedOutsideThePipelineExistInDepthai():
    for owner, names in ((dai, ["NNArchive", "NNModelDescription", "getModelFromZoo", "DeviceInfo", "Pipeline"]),
                         (dai.Device, ["getAllAvailableDevices", "getDeviceName", "getProductName", "getDeviceId",
                                       "getPlatformAsString", "close"]),
                         (dai.Pipeline, ["create", "start", "isRunning", "__enter__", "__exit__"]),
                         (dai.XLinkPlatform, ["X_LINK_RVC4"]), (dai.ImgFrame.Type, ["NV12"]),
                         (dai.CameraBoardSocket, ["CAM_A", "CAM_B", "CAM_C"]),
                         (dai.MessageQueue, ["tryGetAll"]), (dai.NNArchive, ["getInputSize", "getConfigV1"]),
                         (dai.ImgFrame, ["getCvFrame", "getFrame", "getSequenceNum", "getTimestampDevice"]),
                         (dai.ImgDetections, ["detections", "getTimestampDevice"]),
                         (dai.ImgDetection, ["label", "labelName", "confidence", "xmin", "ymin", "xmax", "ymax"])):
        for name in names:
            assert hasattr(owner, name), f"depthai {dai.__version__} has no {owner.__name__}.{name}"


def testEachStreamCanBeSwitchedOff(monkeypatch):
    camera = FakeCamera(scripts(6))
    frames, info, said = run(monkeypatch, camera, 6, useNn=False)
    assert len(frames) == 6 and all(f.detections is None and f.nnSize is None for f in frames)
    assert sum(f.depth is not None for f in frames) == 3
    assert "DetectionNetwork" not in camera.created and info["streams"] == ["color", "depth"] and said == []

    camera = FakeCamera(scripts(6))
    frames, info, said = run(monkeypatch, camera, 6, useDepth=False)
    assert len(frames) == 6 and all(f.depth is None and f.tDepth is None for f in frames)
    assert all(f.detections for f in frames)
    assert "StereoDepth" not in camera.created and info["streams"] == ["color", "nn"] and said == []

    camera = FakeCamera(scripts(6))
    t = time.monotonic()
    frames, info, said = run(monkeypatch, camera, 6, useNn=False, useDepth=False)
    assert len(frames) == 6 and all(f.depth is None and f.detections is None for f in frames)
    assert camera.created == ["Camera"] and time.monotonic() - t < 2.0


def testNetworkResultsThatArriveLateStillMatch(monkeypatch):
    camera = FakeCamera(scripts(8, hostGapS=0.01, nnLateS=0.06))
    frames, _, _ = run(monkeypatch, camera, 8)
    assert [f.seq for f in frames] == list(range(8))
    assert all(f.tDet == f.tDevice and f.detections[0]["label"] == "person" for f in frames)


def testAStreamThatSendsNothingDoesNotHoldTheColorBack(monkeypatch):
    monkeypatch.setattr(oak4, "MATCH_WAIT_S", 0.05)
    monkeypatch.setattr(oak4, "START_WAIT_S", 0.2)
    camera = FakeCamera({**scripts(40, hostGapS=0.02, streams=("color", "nn")), "depth": []})
    frames, info, said = run(monkeypatch, camera, 40)
    assert [f.seq for f in frames] == list(range(40))
    assert all(f.depth is None for f in frames) and all(f.detections for f in frames)
    assert len(said) == 1 and said[0].startswith("depth: nothing received")
    # once the stream is given up on, frames are not delayed any more
    assert frames[-1].tHost - frames[-10].tHost < 0.5


def testAStreamThatStopsMidRunIsReportedOnce(monkeypatch):
    monkeypatch.setattr(oak4, "MATCH_WAIT_S", 0.05)
    monkeypatch.setattr(oak4, "SILENT_S", 0.2)
    script = scripts(40, hostGapS=0.02)
    script["nn"] = script["nn"][:10]
    frames, _, said = run(monkeypatch, FakeCamera(script), 40)
    assert len(frames) == 40
    assert all(f.detections for f in frames[:10]) and all(f.detections is None for f in frames[12:])
    assert len(said) == 1 and said[0].startswith("nn: nothing received")


def testCameraThatRefusesTheNetworkStartsWithoutIt(monkeypatch):
    monkeypatch.setattr(oak4, "RECONNECT_WAIT_S", 0.0)
    camera = FakeCamera(scripts(6), failStart={"nn"})
    frames, info, said = run(monkeypatch, camera, 6, archives=2)
    assert len(frames) == 6 and all(f.detections is None for f in frames)
    assert sum(f.depth is not None for f in frames) == 3
    # both models were tried with depth, then depth alone
    assert camera.starts == [["color", "depth", "nn"], ["color", "depth", "nn"], ["color", "depth"]]
    assert camera.connects == 3 and camera.closes == 2
    assert info["streams"] == ["color", "depth"] and info["model"] is None
    assert [line.split(":")[0] for line in said] == ["the camera did not start with color + depth + nn (fake_model_0.rvc4.tar.xz)",
                                                    "trying again with color + depth + nn (fake_model_1.rvc4.tar.xz)",
                                                    "the camera did not start with color + depth + nn (fake_model_1.rvc4.tar.xz)",
                                                    "trying again with color + depth"]


def testCameraThatRefusesDepthStillGivesColorAndNetwork(monkeypatch):
    monkeypatch.setattr(oak4, "RECONNECT_WAIT_S", 0.0)
    camera = FakeCamera(scripts(4), failStart={"depth"})
    frames, info, _ = run(monkeypatch, camera, 4)
    assert camera.starts == [["color", "depth", "nn"], ["color", "depth"], ["color", "nn"]]
    assert len(frames) == 4 and all(f.depth is None and f.detections for f in frames)


def testColorAloneIsTheLastResort(monkeypatch):
    monkeypatch.setattr(oak4, "RECONNECT_WAIT_S", 0.0)
    camera = FakeCamera(scripts(4), failStart={"depth", "nn"})
    frames, info, _ = run(monkeypatch, camera, 4)
    assert camera.starts[-1] == ["color"] and info["streams"] == ["color"]
    assert len(frames) == 4 and all(f.depth is None and f.detections is None for f in frames)

    camera = FakeCamera(scripts(4), failStart={"color"})
    install(monkeypatch, camera)
    with pytest.raises(RuntimeError, match="refused the pipeline"):
        take(oak4.oak4Frames(SETTINGS, yieldIdle=True, say=lambda line: None), 1)


def testCameraThatStartsButSendsNothingIsTriedAgainWithLess(monkeypatch):
    monkeypatch.setattr(oak4, "RECONNECT_WAIT_S", 0.0)
    monkeypatch.setattr(oak4, "FIRST_FRAME_S", 0.3)
    camera = FakeCamera(scripts(4), quietWith={"nn"})
    frames, info, said = run(monkeypatch, camera, 4)
    assert camera.starts == [["color", "depth", "nn"], ["color", "depth"]]
    assert len(frames) == 4 and all(f.detections is None for f in frames) and frames[0].depth is not None
    assert said[0].startswith("the camera did not start with color + depth + nn (fake_model_0.rvc4.tar.xz): "
                              "no color frames from the camera in the first 0 s")
    assert said[1] == "trying again with color + depth"


def testSetupErrorInOneStreamKeepsTheOthers(monkeypatch):
    camera = FakeCamera(scripts(4), failBuild={"nn"})
    frames, info, said = run(monkeypatch, camera, 4)
    assert len(frames) == 4 and all(f.detections is None for f in frames) and frames[0].depth is not None
    assert said == ["nn off: could not set up the person detector (model does not fit this camera)"]
    assert camera.connects == 1 and info["streams"] == ["color", "depth"]

    camera = FakeCamera(scripts(4), failBuild={"depth"})
    frames, info, said = run(monkeypatch, camera, 4)
    assert len(frames) == 4 and all(f.depth is None for f in frames) and all(f.detections for f in frames)
    assert said == ["depth off: could not set up the stereo pair (stereo said no)"]


def testNoModelMeansNoNetworkButTheRestRuns(monkeypatch):
    camera = FakeCamera(scripts(4))
    frames, info, _ = run(monkeypatch, camera, 4, archives=0)
    assert len(frames) == 4 and all(f.detections is None for f in frames) and frames[0].depth is not None
    assert "DetectionNetwork" not in camera.created


def testPipelineThatStopsByItselfIsAnError(monkeypatch):
    camera = FakeCamera(scripts(200, hostGapS=0.01), stopAfterS=0.3)
    install(monkeypatch, camera)
    got = []
    with pytest.raises(RuntimeError, match="stopped by itself after"):
        for frame in oak4.oak4Frames(SETTINGS, say=lambda line: None):
            got.append(frame)
    assert 5 < len(got) < 60


def testNoColorFramesIsAnError(monkeypatch):
    monkeypatch.setattr(oak4, "FIRST_FRAME_S", 0.3)
    camera = FakeCamera({"color": [], "depth": scripts(5)["depth"]})
    install(monkeypatch, camera)
    with pytest.raises(RuntimeError, match="no color frames from the camera in the first"):
        take(oak4.oak4Frames(SETTINGS, useNn=False, useDepth=False, yieldIdle=True, say=lambda line: None), 1)

    monkeypatch.setattr(oak4, "NO_FRAMES_S", 0.3)
    camera = FakeCamera(scripts(3))
    install(monkeypatch, camera)
    got = []
    with pytest.raises(RuntimeError, match="no color frames from the camera"):
        for frame in oak4.oak4Frames(SETTINGS, say=lambda line: None):
            got.append(frame)
    assert len(got) == 3


def testSlowCallerLosesFramesInsteadOfMemory(monkeypatch):
    monkeypatch.setattr(oak4, "OUT_QUEUE", 4)
    camera = FakeCamera(scripts(30, hostGapS=0.005, streams=("color",)))
    install(monkeypatch, camera)
    info, said = {}, []
    frames = oak4.oak4Frames(SETTINGS, useNn=False, useDepth=False, yieldIdle=True, say=said.append, info=info)
    first = next(f for f in frames if f is not None)
    time.sleep(0.6)
    rest = take(frames, 30, timeoutS=1.0)
    assert first.seq == 0 and 0 < len(rest) <= 5
    assert info["dropped"] >= 20 and said == ["the program is not keeping up with the camera, frames are being dropped"]


def testMessageThatCannotBeReadIsSkippedAndSaidOnce(monkeypatch):
    script = scripts(6, streams=("color",))
    script["color"][2] = (script["color"][2][0], detMsg(2))
    script["color"][3] = (script["color"][3][0], detMsg(3))
    frames, _, said = run(monkeypatch, FakeCamera(script), 4, useNn=False, useDepth=False)
    assert [f.seq for f in frames] == [0, 1, 4, 5]
    assert len(said) == 1 and said[0].startswith("color: could not read a message")

    # when no color frame can be read at all, that is an error and not a silent wait
    monkeypatch.setattr(oak4, "FIRST_FRAME_S", 0.3)
    camera = FakeCamera({"color": [(0.0, detMsg(i)) for i in range(50)]})
    install(monkeypatch, camera)
    with pytest.raises(RuntimeError, match="no color frames from the camera in the first"):
        take(oak4.oak4Frames(SETTINGS, useNn=False, useDepth=False, yieldIdle=True, say=lambda line: None), 1)


def testRealMessageConversions():
    nv12 = dai.ImgFrame()
    nv12.setCvFrame(np.full((1080, 1920, 3), 90, np.uint8), dai.ImgFrame.Type.NV12)
    image = nv12.getCvFrame()
    assert image.shape == (1080, 1920, 3) and image.dtype == np.uint8 and abs(int(image.mean()) - 90) <= 3
    assert np.array_equal(depthMsg(3, (800, 1280)).getFrame(), depthImage(3, (800, 1280)))
    assert oak4.secs(depthMsg(3).getTimestampDevice()) == pytest.approx(T0_DEVICE + 0.304)
    msg = detMsg(0, [(1, 0.123456, [0.1, 0.2, 0.3, 0.4]), (7, 0.5, [0, 0, 1, 1])])
    msg.detections[1].labelName = "boat"
    assert oak4.toDetections(msg, LABELS) == [
        {"label": "bicycle", "confidence": 0.1235, "box": [0.1, 0.2, 0.3, 0.4]},
        {"label": "boat", "confidence": 0.5, "box": [0.0, 0.0, 1.0, 1.0]}]
    assert oak4.toDetections(detMsg(0, [(9, 0.5, [0, 0, 1, 1])]), LABELS)[0]["label"] == "9"
    described = oak4.describeMessage(colorMsg(0))
    assert described["Width"] == "192" and described["Height"] == "108"
    assert oak4.describeMessage(detMsg(0)) == {}


def testStartPlans():
    a, b = ("a", None), ("b", None)
    assert oak4.startPlans([a, b], True) == [(a, True), (b, True), (None, True), (a, False), (None, False)]
    assert oak4.startPlans([a], False) == [(a, False), (None, False)]
    assert oak4.startPlans([], True) == [(None, True), (None, False)]
    assert oak4.startPlans([], False) == [(None, False)]


def fakeDai(found, connect=None):
    class Device:
        getAllAvailableDevices = staticmethod(lambda: found)

        def __new__(cls, name):
            return connect(name)
    return SimpleNamespace(Device=Device, XLinkPlatform=dai.XLinkPlatform, DeviceInfo=lambda name: name)


def deviceInfo(name, platform):
    return SimpleNamespace(name=name, platform=platform)


def testDiscoveryPicksTheOak4(monkeypatch):
    import threading
    monkeypatch.setattr(oak4, "DISCOVER_WAIT_S", 0.0)
    stop = threading.Event()
    oakt = deviceInfo("169.254.1.222", dai.XLinkPlatform.X_LINK_MYRIAD_X)
    cam = deviceInfo("169.254.44.5", dai.XLinkPlatform.X_LINK_RVC4)
    monkeypatch.setattr(oak4, "dai", fakeDai([oakt, cam]))
    assert oak4.findCamera(stop) == "169.254.44.5"
    monkeypatch.setattr(oak4, "dai", fakeDai([oakt]))
    with pytest.raises(RuntimeError, match="no OAK 4 found by discovery, depthai only sees 169.254.1.222"):
        oak4.findCamera(stop)
    monkeypatch.setattr(oak4, "dai", fakeDai([]))
    with pytest.raises(RuntimeError, match="no OAK 4 found by discovery. Check power"):
        oak4.findCamera(stop)


def testConnectFallsBackFromADeadAddressToDiscovery(monkeypatch):
    import threading
    monkeypatch.setattr(oak4, "DISCOVER_WAIT_S", 0.0)
    cam = deviceInfo("169.254.44.5", dai.XLinkPlatform.X_LINK_RVC4)
    tried, said = [], []

    def device(name):
        tried.append(name)
        if name != "169.254.44.5":
            raise RuntimeError("Cannot find any device with given deviceInfo")
        return "the device"
    monkeypatch.setattr(oak4, "dai", fakeDai([cam], device))
    assert oak4.connectDevice("169.254.9.9", threading.Event(), said.append) == ("the device", "169.254.44.5")
    assert tried == ["169.254.9.9", "169.254.44.5"] and "looking for it by discovery" in said[0]
    assert oak4.connectDevice(None, threading.Event(), said.append) == ("the device", "169.254.44.5")


def testLocalModelsOrder(tmp_path, monkeypatch):
    year1 = tmp_path / "Year_1_Code" / "ws" / ".depthai_cached_models" / "abc"
    cache = tmp_path / ".depthai_cached_models" / "def"
    other = tmp_path / "Year_1_Code" / "ws" / "models"
    for folder, name in ((year1, "YOLOv6_Nano-R2_COCO_512x288.rvc4.tar.xz"), (cache, "yolov6n-r2-288x512.rvc4.tar.xz"),
                         (cache, "something_else.rvc4.tar.xz"), (other, "yolov6_outside_a_cache.rvc4.tar.xz")):
        folder.mkdir(parents=True, exist_ok=True)
        (folder / name).write_bytes(b"")
    monkeypatch.setattr(oak4, "YEAR1_DIR", tmp_path / "Year_1_Code")
    monkeypatch.setattr(oak4, "MODEL_CACHE", tmp_path / ".depthai_cached_models")
    assert [p.name for p in oak4.localModels({})] == ["YOLOv6_Nano-R2_COCO_512x288.rvc4.tar.xz",
                                                      "yolov6n-r2-288x512.rvc4.tar.xz"]
    assert oak4.localModels({"modelPath": str(tmp_path / "mine.tar.xz")}) == [tmp_path / "mine.tar.xz"]
    monkeypatch.setattr(oak4, "YEAR1_DIR", tmp_path / "nothing")
    monkeypatch.setattr(oak4, "MODEL_CACHE", tmp_path / "nothing_either")
    assert oak4.localModels({}) == []


def testMissingModelIsSaidAndNotFatal(tmp_path, monkeypatch):
    def noInternet():
        raise RuntimeError("no internet")
    monkeypatch.setattr(oak4, "YEAR1_DIR", tmp_path / "nothing")
    monkeypatch.setattr(oak4, "MODEL_CACHE", tmp_path / "nothing_either")
    monkeypatch.setattr(oak4, "fetchModel", noInternet)
    said = []
    assert oak4.loadArchives({}, said.append) == []
    assert len(said) == 2 and "nn off: could not download the model (no internet)" in said[1]
    said = []
    (tmp_path / "broken.rvc4.tar.xz").write_bytes(b"not an archive")
    assert oak4.loadArchives({"modelPath": str(tmp_path / "broken.rvc4.tar.xz")}, said.append) == []
    assert said[-1] == "nn off: no model archive could be loaded"


# Only where a model archive is on the machine (last year's code or a --fetchModel cache).
def testModelArchivesOnThisMachineLoad():
    paths = oak4.localModels(SETTINGS)
    if not paths:
        pytest.skip("no OAK 4 model archive on this machine")
    for path, archive in oak4.loadArchives(SETTINGS, print):
        width, height = archive.getInputSize()
        assert width == 512 and height in (288, 384)
        assert oak4.modelClasses(archive)[0] == "person"
        assert dai.Platform.RVC4 in archive.getSupportedPlatforms()
    assert len(oak4.loadArchives(SETTINGS, print)) == len(paths)


def testFakeArchiveMatchesTheRealArchiveCalls():
    assert oak4.modelClasses(FakeArchive()) == LABELS and FakeArchive().getInputSize() == NN_SIZE
    assert specs.OAK4_COLOR_WIDTH == oak4.COLOR_SIZE[0]
