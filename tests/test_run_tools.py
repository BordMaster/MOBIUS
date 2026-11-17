import importlib.util
import sys
import time
from pathlib import Path

import numpy as np
import pytest

from mobius.config import loadConfig
from mobius.sources.frame import LidarFrame, ThermalFrame
from mobius.sources.replay import readMarkers, replayFrames

REPO_DIR = Path(__file__).resolve().parents[1]

# --seconds and --note on the thermal and lidar run tools. The OAK 4 tool has its own file.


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


def thermalSamples(folder, count=6):
    samples = folder / "samples"
    samples.mkdir(parents=True)
    for i in range(count):
        np.save(samples / f"{i:04d}_thermal.npy", np.full((192, 256), 25.0 + i, np.float16))
    return folder


def lidarSamples(folder, count=6):
    samples = folder / "samples"
    samples.mkdir(parents=True)
    for i in range(count):
        np.save(samples / f"{i:04d}_cloud.npy", np.array([[20.0, -2.0, 0.5, 180.0]] * 5, np.float32))
    return folder


SAMPLES = {"run_oakt": thermalSamples, "run_mid40": lidarSamples}


@pytest.mark.parametrize("name", ["run_oakt", "run_mid40"])
def testSecondsAndNoteOnSamples(name, tmp_path, monkeypatch, capsys):
    tool = loadTool(name)
    survey = SAMPLES[name](tmp_path / "survey")
    runTool(tool, monkeypatch, tmp_path, "--samples", str(survey), "--record", "cap", "--seconds", "3",
            "--note", "person at 10 m", "--noShow")
    out = capsys.readouterr().out
    assert "marker saved: person at 10 m" in out and ("done: 3 frames" in out or "done: 3 slices" in out)
    folder = next((tmp_path / "recordings").iterdir())
    assert readMarkers(folder) == [(0.0, "person at 10 m")]
    assert [f.seq for f in replayFrames(folder)] == [0, 1, 2]

    runTool(tool, monkeypatch, tmp_path, "--replay", folder.name, "--seconds", "2", "--out", str(tmp_path / "out.jsonl"))
    out = capsys.readouterr().out
    assert "marker: person at 10 m" in out and ("done: 2 frames" in out or "done: 2 slices" in out)
    runTool(tool, monkeypatch, tmp_path, "--samples", str(survey), "--out", str(tmp_path / "out.jsonl"))
    out = capsys.readouterr().out
    assert "done: 6 frames" in out or "done: 6 slices" in out


@pytest.mark.parametrize("name", ["run_oakt", "run_mid40"])
def testNoteNeedsRecord(name, tmp_path, monkeypatch, capsys):
    with pytest.raises(SystemExit):
        runTool(loadTool(name), monkeypatch, tmp_path, "--note", "person at 10 m")
    assert "--note needs --record" in capsys.readouterr().err


# a sensor that sends two frames and then nothing: only the idle ticks keep coming
def quietSource(frames, asked):
    def source(*args, yieldIdle=False, **kwargs):
        asked.append(yieldIdle)
        for frame in frames:
            frame.tHost = time.monotonic()
            yield frame
        while True:
            time.sleep(0.02)
            yield None
    return source


def testSecondsEndsAThermalRunWhoseCameraWentQuiet(tmp_path, monkeypatch, capsys):
    pytest.importorskip("depthai")
    from mobius.sources import oakt
    asked = []
    frames = [ThermalFrame(i, 0.0, None, np.full((192, 256), 25.0, np.float32)) for i in range(2)]
    monkeypatch.setattr(oakt, "oaktFrames", quietSource(frames, asked))
    t = time.monotonic()
    runTool(loadTool("run_oakt"), monkeypatch, tmp_path, "--seconds", "0.4", "--record", "quiet", "--note", "empty scene")
    assert 0.3 < time.monotonic() - t < 3.0 and asked == [True]
    assert "done: 2 frames" in capsys.readouterr().out
    folder = next((tmp_path / "recordings").iterdir())
    assert len(readMarkers(folder)) == 1 and len(list(replayFrames(folder))) == 2


def testSecondsEndsALidarRunWhoseSensorWentQuiet(tmp_path, monkeypatch, capsys):
    from mobius.sources import mid40
    asked = []
    frames = [LidarFrame(i, 0.0, None, np.zeros((0, 4), np.float32), 10000, 0) for i in range(2)]
    monkeypatch.setattr(mid40, "mid40Frames", quietSource(frames, asked))
    t = time.monotonic()
    runTool(loadTool("run_mid40"), monkeypatch, tmp_path, "--seconds", "0.4")
    assert 0.3 < time.monotonic() - t < 3.0 and asked == [True]
    assert "done: 2 slices" in capsys.readouterr().out
