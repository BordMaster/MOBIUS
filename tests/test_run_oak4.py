import importlib.util
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

pytest.importorskip("depthai")

from fake_oak4 import FakeCamera, colorMsg, depthMsg, install, scripts
from mobius import specs
from mobius.config import loadConfig
from mobius.detection import Detection
from mobius.recorder import LIDAR, Recorder
from mobius.sources import oak4
from mobius.sources.frame import LidarFrame, Oak4Frame
from mobius.sources.replay import readMarkers, readMeta, replayFrames

REPO_DIR = Path(__file__).resolve().parents[1]

# The window itself (cv2.imshow) can't be opened here, and there is no camera. These run the
# tool's main loop against the fake camera and draw the view into an array.


def loadTool(name):
    spec = importlib.util.spec_from_file_location(name, REPO_DIR / "tools" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def runTool(tool, monkeypatch, tmp_path, *argv):
    config = loadConfig(localPath=None)
    config["recordingsDir"] = str(tmp_path / "recordings")
    monkeypatch.setattr(tool, "loadConfig", lambda: config)
    monkeypatch.setattr(sys, "argv", ["tool", *argv])
    tool.main()


def readLines(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


# a person 6 m away straight ahead, in full-size images so the depth mapping is the real one
def personScripts(count, hostGapS=0.02):
    out = scripts(count, hostGapS=hostGapS, boxes=[(0, 0.8, [0.45, 0.3, 0.55, 0.7]), (2, 0.6, [0.1, 0.1, 0.2, 0.2])])
    colorShape = (specs.OAK4_COLOR_HEIGHT, specs.OAK4_COLOR_WIDTH)
    depthShape = (specs.OAK4_MONO_HEIGHT, specs.OAK4_MONO_WIDTH)
    out["color"] = [(t, colorMsg(i, colorShape)) for i, (t, _) in enumerate(out["color"])]
    for i, (t, _) in enumerate(out["depth"]):
        msg = depthMsg(i, depthShape)
        msg.setFrame(np.full(depthShape, 6000, np.uint16))
        out["depth"][i] = (t, msg)
    return out


def testLiveRunAgainstTheFakeCameraRecordsAndReplaysTheSame(tmp_path, monkeypatch, capsys):
    tool = loadTool("run_oak4")
    monkeypatch.setattr(oak4, "NO_FRAMES_S", 0.5)
    camera = FakeCamera(personScripts(12))
    install(monkeypatch, camera)
    with pytest.raises(SystemExit):
        runTool(tool, monkeypatch, tmp_path, "--record", "dock", "--noShow", "--note", "person at 6 m")
    out = capsys.readouterr().out
    assert "camera: OAK-4-FAKE at 169.254.7.7, streams color + depth + nn, model fake_model_0.rvc4.tar.xz (512x384)" in out
    assert "marker saved: person at 6 m" in out
    assert "camera error: no color frames from the camera" in out
    assert "done: 12 frames, 0 dropped, 6 with depth, 12 with nn results, 12 detections, 12 with a range" in out
    assert "recorded 12 frames (6 with depth)" in out and "0 left out by the recorder" in out

    folder = next((tmp_path / "recordings").iterdir())
    assert folder.name.startswith("dock_")
    meta = readMeta(folder)
    assert meta["sensor"] == "oak4" and meta["frames"] == 12 and meta["nnSize"] == [512, 384]
    assert meta["camera"]["streams"] == ["color", "depth", "nn"] and meta["camera"]["deviceName"] == "OAK-4-FAKE"
    live = readLines(folder / "detections.jsonl")
    assert len(live) == 12
    assert readMarkers(folder) == [(live[0]["tHost"], "person at 6 m")]
    det = Detection.fromDict(live[-1]["detections"][0])
    assert det.sensor == "oak4" and det.rangeM == pytest.approx(6.0, abs=0.05) and det.azDeg == pytest.approx(0.0, abs=0.01)
    assert det.trackId == 1 and det.extra["label"] == "person" and len(live[-1]["detections"]) == 1
    assert live[1]["depthAgeS"] > 0 and live[1]["detections"][0]["rangeM"] == pytest.approx(6.0, abs=0.05)

    runTool(tool, monkeypatch, tmp_path, "--replay", folder.name, "--noShow", "--out", str(tmp_path / "replay.jsonl"))
    assert readLines(tmp_path / "replay.jsonl") == live
    assert "marker: person at 6 m" in capsys.readouterr().out


def testSecondsStopsALiveRunByItself(tmp_path, monkeypatch, capsys):
    tool = loadTool("run_oak4")
    camera = FakeCamera(scripts(400, hostGapS=0.01))
    install(monkeypatch, camera)
    runTool(tool, monkeypatch, tmp_path, "--seconds", "0.5", "--noShow")
    out = capsys.readouterr().out
    assert "camera error" not in out and "no detections.jsonl written" in out
    frames = int(out.split("done: ")[1].split(" frames")[0])
    assert 25 <= frames <= 60
    assert not (tmp_path / "recordings").exists()


def testSecondsAlsoEndsARunWhoseCameraWentQuiet(tmp_path, monkeypatch, capsys):
    tool = loadTool("run_oak4")
    monkeypatch.setattr(oak4, "NO_FRAMES_S", 30.0)
    camera = FakeCamera(scripts(5))
    install(monkeypatch, camera)
    runTool(tool, monkeypatch, tmp_path, "--seconds", "0.6", "--noShow", "--noDepth")
    out = capsys.readouterr().out
    assert "done: 5 frames, 0 dropped, 0 with depth, 5 with nn results" in out and "camera error" not in out


def testStreamsCanBeSwitchedOffLiveAndInReplay(tmp_path, monkeypatch, capsys):
    tool = loadTool("run_oak4")
    monkeypatch.setattr(oak4, "NO_FRAMES_S", 0.5)
    camera = FakeCamera(personScripts(6))
    install(monkeypatch, camera)
    with pytest.raises(SystemExit):
        runTool(tool, monkeypatch, tmp_path, "--record", "full", "--noShow")
    folder = next((tmp_path / "recordings").iterdir())
    capsys.readouterr()

    runTool(tool, monkeypatch, tmp_path, "--replay", str(folder), "--noDepth", "--out", str(tmp_path / "a.jsonl"))
    assert "done: 6 frames, 0 dropped, 0 with depth, 6 with nn results, 6 detections, 0 with a range" in capsys.readouterr().out
    runTool(tool, monkeypatch, tmp_path, "--replay", str(folder), "--noNn", "--out", str(tmp_path / "b.jsonl"))
    assert "done: 6 frames, 0 dropped, 3 with depth, 0 with nn results, 0 detections, 0 with a range" in capsys.readouterr().out

    for flag, built in (("--noNn", ["color", "depth"]), ("--noDepth", ["color", "nn"])):
        camera = FakeCamera(personScripts(3))
        install(monkeypatch, camera)
        with pytest.raises(SystemExit):
            runTool(tool, monkeypatch, tmp_path, flag, "--noShow")
        assert camera.starts == [built]


def testNoCameraLeavesNoFolderAndOneErrorLine(tmp_path, monkeypatch, capsys):
    tool = loadTool("run_oak4")

    def noCamera(ip, stop, say, tries=1):
        raise RuntimeError("no OAK 4 found by discovery. Check power")
    monkeypatch.setattr(oak4, "loadArchives", lambda settings, say: [])
    monkeypatch.setattr(oak4, "connectDevice", noCamera)
    with pytest.raises(SystemExit) as stopped:
        runTool(tool, monkeypatch, tmp_path, "--record", "dock", "--note", "x", "--seconds", "5")
    out = capsys.readouterr().out
    assert stopped.value.code == 1 and "camera error: no OAK 4 found by discovery" in out and "done: 0 frames" in out
    assert not (tmp_path / "recordings").exists()


def testNoteNeedsRecord(tmp_path, monkeypatch):
    tool = loadTool("run_oak4")
    with pytest.raises(SystemExit):
        runTool(tool, monkeypatch, tmp_path, "--note", "person at 10 m")


def testSamplesRunWithoutNetworkResults(tmp_path, monkeypatch, capsys):
    tool = loadTool("run_oak4")
    samples = tmp_path / "survey" / "samples"
    samples.mkdir(parents=True)
    for i in range(4):
        cv2.imwrite(str(samples / f"{i:04d}_rgb.jpg"), np.full((1080, 1920, 3), 60 + i, np.uint8))
        np.save(samples / f"{i:04d}_depth_mm.npy", np.full((800, 1280), 3000, np.uint16))
    runTool(tool, monkeypatch, tmp_path, "--samples", str(tmp_path / "survey"), "--record", "s", "--seconds", "3")
    out = capsys.readouterr().out
    assert "done: 3 frames, 0 dropped, 3 with depth, 0 with nn results, 0 detections, 0 with a range" in out
    folder = next((tmp_path / "recordings").iterdir())
    assert len(list(replayFrames(folder))) == 3
    with pytest.raises(SystemExit, match="no \\*_rgb.jpg"):
        runTool(tool, monkeypatch, tmp_path, "--samples", str(tmp_path / "nothing"))


def testEachToolRefusesTheOtherSensorsRecordings(tmp_path, monkeypatch):
    tool = loadTool("run_oak4")
    config = loadConfig(localPath=None)
    stereo = Recorder("dock", config, sensor="oak4", root=tmp_path / "recordings")
    stereo.add(Oak4Frame(0, 1.0, None, np.zeros((108, 192, 3), np.uint8)))
    stereo.close()
    lidar = Recorder("pool", config, sensor=LIDAR, root=tmp_path / "recordings")
    lidar.add(LidarFrame(0, 1.0, None, np.zeros((0, 4), np.float32), 100, 0))
    lidar.close()
    with pytest.raises(SystemExit, match="mid40 recording, use tools/run_mid40.py"):
        runTool(tool, monkeypatch, tmp_path, "--replay", str(lidar.folder))
    with pytest.raises(SystemExit, match="oak4 recording, use tools/run_oak4.py"):
        runTool(loadTool("run_oakt"), monkeypatch, tmp_path, "--replay", stereo.folder.name)
    with pytest.raises(SystemExit, match="oak4 recording, use tools/run_oak4.py"):
        runTool(loadTool("run_mid40"), monkeypatch, tmp_path, "--replay", str(stereo.folder))


def testViewDrawsWithoutAWindow():
    tool = loadTool("run_oak4")
    color = np.full((1080, 1920, 3), 40, np.uint8)
    camera = [{"label": "person", "confidence": 0.8, "box": [0.45, 0.3, 0.55, 0.7]},
              {"label": "chair", "confidence": 0.5, "box": [0.1, 0.5, 0.2, 0.8]}]
    frame = Oak4Frame(3, 10.0, 1.0, color, None, camera, (512, 384))
    tracked = Detection("oak4", 10.0, 0.0, 0.0, 7.6, 22.0, 0.8, rangeM=6.04, trackId=3,
                        extra={"label": "person", "confidence": 0.8, "boxPx": [864, 252, 192, 576]})
    info = {"camera": 2, "people": 1, "kept": 1, "withRange": 1, "depthAgeS": 0.1}
    view = tool.render(frame, [tracked], info, 10.0)
    assert view.shape == (540 + tool.BAR_PX, tool.VIEW_W, 3) and view.dtype == np.uint8
    assert (view == tool.TRACK_COLOR).all(axis=2).any() and (view == tool.OTHER_COLOR).all(axis=2).any()
    loose = Detection("oak4", 10.0, 0.0, 0.0, 7.6, 22.0, 0.8, extra=tracked.extra)
    view = tool.render(frame, [loose], {**info, "camera": None, "depthAgeS": None}, 0.0)
    assert not (view == tool.TRACK_COLOR).all(axis=2).any() and (view == tool.LOOSE_COLOR).all(axis=2).any()
    assert tool.render(Oak4Frame(0, 0.0, None, color), [], {**info, "camera": None, "depthAgeS": None}, 0.0).shape == view.shape


def testSummaryLine():
    tool = loadTool("run_oak4")
    summary = tool.Summary()
    info = {"camera": 2, "people": 1, "kept": 1, "withRange": 1, "depthAgeS": 0.0}
    det = Detection("oak4", 1.0, 5.7, -1.4, 0.5, 0.4, 0.82, rangeM=7.42, trackId=2, extra={})
    color = np.zeros((108, 192, 3), np.uint8)
    for i in range(11):
        depth = np.zeros((80, 128), np.uint16) if i % 2 == 0 else None
        line = summary.add(Oak4Frame(i, 100.0 + i * 0.1, None, color, depth, []), [det], info)
    assert "frames  10" in line and "10.0 fps" in line and "depth   5" in line and "nn  10" in line
    assert "tracks  1" in line and "7.42 m" in line and "conf 0.82" in line
    assert summary.total["ranged"] == 11 and summary.total["depth"] == 6


def testCameraFovCheckFlagsADifference():
    tool = loadTool("run_oak4")
    same = {"nnSize": [512, 384], "streamInfo": {"color": {"transformHFov": 67.5, "transformVFov": 41.2},
                                                 "nn": {"transformHFov": 67.4, "transformVFov": 53.3}}}
    lines = tool.fovLines(same, (1920, 1080))
    assert len(lines) == 2 and "color: camera says 67.5 x 41.2 deg, the bearings assume 67.5 x 41.2 deg" in lines[0]
    assert not any("DIFFERENT" in line for line in lines)
    other = {"nnSize": [512, 384], "streamInfo": {"nn": {"transformHFov": 67.4, "transformVFov": 41.2}}}
    assert "DIFFERENT" in tool.fovLines(other, (1920, 1080))[0]
    assert tool.fovLines({"streamInfo": {"color": {"transformHFov": 0.0, "transformVFov": 0.0}}}, (1920, 1080)) == []
    assert tool.fovLines({}, None) == []
