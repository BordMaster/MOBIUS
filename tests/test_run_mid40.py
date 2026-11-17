import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from fake_mid40 import LOCALHOST, POINTS_PER_PACKET, FakeMid40, freePorts
from mobius.config import loadConfig
from mobius.detection import Detection
from mobius.sources import mid40
from mobius.sources.frame import LIDAR_POINT_DTYPE, LidarFrame

REPO_DIR = Path(__file__).resolve().parents[1]

# The window itself (cv2.imshow) can't be opened here. These run the tool's main loop without
# it and draw the two views into an array.


def loadTool(name):
    spec = importlib.util.spec_from_file_location(name, REPO_DIR / "tools" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def makeSamples(folder, count=3):
    samples = folder / "samples"
    samples.mkdir(parents=True)
    for i in range(count):
        rng = np.random.default_rng(i)
        points = np.empty((30, 4), np.float32)
        points[:, :3] = np.array([20.0, -2.0, 0.5]) + (rng.random((30, 3)) - 0.5) * 0.2
        points[:, 3] = 180
        np.save(samples / f"{i:04d}_cloud.npy", np.round(points, 3))
    return folder


def runTool(tool, monkeypatch, tmp_path, *argv):
    config = loadConfig(localPath=None)
    config["recordingsDir"] = str(tmp_path / "recordings")
    config["mid40"] = {"sensorIp": LOCALHOST, "hostIp": LOCALHOST, "sliceS": 0.05}
    monkeypatch.setattr(tool, "loadConfig", lambda: config)
    monkeypatch.setattr(sys, "argv", ["tool", *argv])
    tool.main()


def readLines(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


def testSamplesThenRecordThenReplayGiveTheSameDetections(tmp_path, monkeypatch, capsys):
    tool = loadTool("run_mid40")
    survey = makeSamples(tmp_path / "survey")
    runTool(tool, monkeypatch, tmp_path, "--samples", str(survey), "--noShow", "--record", "bench")
    out = capsys.readouterr().out
    assert "done: 3 slices, 90 returns, 3 detections" in out
    assert "20.10 m" in out and "retro 30" in out

    folder = next((tmp_path / "recordings").iterdir())
    assert folder.name.startswith("bench_")
    assert json.loads((folder / "meta.json").read_text())["sensor"] == "mid40"
    live = readLines(folder / "detections.jsonl")
    assert len(live) == 3
    det = Detection.fromDict(live[1]["detections"][0])
    assert det.sensor == "mid40" and det.rangeM == pytest.approx(20.1, abs=0.1) and det.extra["nPoints"] == 30
    assert live[1]["gatedPoints"] == 30 and live[1]["shots"] is None

    runTool(tool, monkeypatch, tmp_path, "--replay", folder.name, "--noShow", "--out", str(tmp_path / "replay.jsonl"))
    assert readLines(tmp_path / "replay.jsonl") == live


def testEachToolRefusesTheOtherSensorsRecording(tmp_path, monkeypatch):
    lidarTool = loadTool("run_mid40")
    runTool(lidarTool, monkeypatch, tmp_path, "--samples", str(makeSamples(tmp_path / "survey")), "--record", "bench")
    folder = next((tmp_path / "recordings").iterdir())
    with pytest.raises(SystemExit, match="mid40 recording"):
        runTool(loadTool("run_oakt"), monkeypatch, tmp_path, "--replay", str(folder))
    with pytest.raises(SystemExit, match="no \\*_cloud.npy"):
        runTool(lidarTool, monkeypatch, tmp_path, "--samples", str(tmp_path / "nothing"))


def testViewsDrawWithoutAWindow():
    tool = loadTool("run_mid40")
    rng = np.random.default_rng(1)
    cloud = np.empty((500, 4), np.float32)
    cloud[:, 0] = 5 + 40 * rng.random(500)
    cloud[:, 1] = (rng.random(500) - 0.5) * 10
    cloud[:, 2] = rng.random(500)
    cloud[:, 3] = 30
    det = Detection("mid40", 1.0, 5.7, 1.4, 0.5, 0.4, 0.6, rangeM=20.1, trackId=3,
                    extra={"nPoints": 12, "minM": [19.9, -2.1, 0.4], "extentM": [0.2, 0.2, 0.2]})
    info = {"returnFraction": 0.012, "gatedPoints": 500, "groups": 4, "droppedSize": 1}
    view = tool.render(cloud, [det], info, 10.0)
    assert view.shape == (tool.VIEW_SIZE + tool.BAR_PX, 2 * tool.VIEW_SIZE, 3) and view.dtype == np.uint8
    assert (view == tool.TRACK_COLOR).all(axis=2).any()
    empty = tool.render(np.zeros((0, 4), np.float32), [], {**info, "returnFraction": None}, 0.0)
    assert empty.shape == view.shape
    assert tool.pickViewRange(cloud, None) == 50 and tool.pickViewRange(cloud, 30.0) == 30.0


def testSummaryLine():
    tool = loadTool("run_mid40")
    summary = tool.Summary()
    info = {"gatedPoints": 12, "groups": 2, "droppedSize": 1}
    det = Detection("mid40", 1.0, 5.7, 1.4, 0.5, 0.4, 0.6, rangeM=20.1, extra={"nPoints": 12, "nRetro": 2})
    for i in range(11):
        frame = LidarFrame(i, 100.0 + i * 0.1, None, np.zeros((0, 4), np.float32), 10000, 100)
        line = summary.add(frame, [det], info)
    assert "slices  10" in line and "returns   1.0 %" in line and "20.10 m" in line and "retro 2" in line


# open water with one small thing at 20 m: two returns per packet, the rest of the shots empty
def waterScene(packets=600):
    rng = np.random.default_rng(4)
    shots = np.zeros((packets, POINTS_PER_PACKET), LIDAR_POINT_DTYPE)
    for k in range(packets):
        for j in (10, 60):
            shots[k][j] = (20000 + rng.integers(-100, 100), -2000 + rng.integers(-100, 100),
                           500 + rng.integers(-100, 100), 30)
    return shots


def testLiveRunAgainstTheFakeSensorRecordsAndReplaysTheSame(tmp_path, monkeypatch, capsys):
    tool = loadTool("run_mid40")
    fake = FakeMid40(waterScene(), goQuiet=True)
    cmd, data, imu = freePorts(3)
    monkeypatch.setattr(mid40, "PORTS", {"broadcast": None, "sensor": fake.port, "cmd": cmd, "data": data, "imu": imu})
    monkeypatch.setattr(mid40, "DATA_TIMEOUT_S", 0.5)
    monkeypatch.setattr(mid40, "STOP_TIMEOUT_S", 0.3)
    try:
        with pytest.raises(SystemExit):
            runTool(tool, monkeypatch, tmp_path, "--record", "pool", "--noShow")
    finally:
        fake.close()
    out = capsys.readouterr().out
    assert "sensor error: no point packets" in out
    assert "1200 returns, 2.0 % of shots returned" in out

    folder = next((tmp_path / "recordings").iterdir())
    live = readLines(folder / "detections.jsonl")
    assert sum(line["returns"] for line in live) == 1200
    last = live[-1]["detections"]
    assert len(last) == 1 and last[0]["trackId"] == 1
    assert last[0]["rangeM"] == pytest.approx(20.1, abs=0.1) and last[0]["azDeg"] == pytest.approx(5.7, abs=0.3)
    assert fake.count(0, 4, b"\x00") == 1

    runTool(tool, monkeypatch, tmp_path, "--replay", str(folder), "--noShow", "--out", str(tmp_path / "replay.jsonl"))
    assert readLines(tmp_path / "replay.jsonl") == live
