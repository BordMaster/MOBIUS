import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from app.session import ThermalSession
from app.settings import saveLocal
from mobius import specs
from mobius.config import DEFAULT_PATH, loadConfig
from mobius.sources.frame import ThermalFrame
from mobius.sources.replay import readMarkers, replayFrames

REPO_DIR = Path(__file__).resolve().parents[1]
SURVEY_DIR = REPO_DIR / "data" / "surveys" / "oakt_survey_20261105_152715"
W = specs.OAKT_THERMAL_WIDTH
H = specs.OAKT_THERMAL_HEIGHT
FRAME_S = 0.06
BLOB_X, BLOB_Y = 180, 60


def makeFrames(count=8, deltaC=5.0):
    frames = []
    for i in range(count):
        rng = np.random.default_rng(i)
        temps = (27.0 + 0.05 * rng.standard_normal((H, W))).astype(np.float16).astype(np.float32)
        temps[BLOB_Y:BLOB_Y + 2, BLOB_X:BLOB_X + 2] += deltaC
        frames.append(ThermalFrame(100 + i, 50.0 + i * FRAME_S, 1.0 + i * FRAME_S, temps))
    return frames


def makeSession(tmp_path, **thermal):
    config = loadConfig(localPath=None)
    config["recordingsDir"] = str(tmp_path / "recordings")
    config["thermal"].update(thermal)
    session = ThermalSession(config)
    session.setSpeed(None)
    return session


def testClipFramesInResultsOut(tmp_path):
    frames = makeFrames()
    session = makeSession(tmp_path)
    session.startClip(frames, label="synthetic")
    results = []
    while session.wantsStep():
        result = session.step()
        if result is not None:
            results.append(result)
    assert [r.frame.seq for r in results] == [f.seq for f in frames]
    assert all(len(r.detections) == 1 for r in results)
    assert results[0].detections[0].extra["boxPx"] == [BLOB_X, BLOB_Y, 2, 2]
    assert [r.detections[0].trackId for r in results[:3]] == [None, None, 1]
    assert results[-1].detections[0].trackId == 1
    stats = results[-1].stats
    assert stats["source"] == "synthetic"
    assert stats["frames"] == 8 and stats["invalid"] == 0 and stats["detections"] == 1
    assert stats["index"] == 7 and stats["count"] == 8
    assert stats["fps"] == pytest.approx(1 / FRAME_S, rel=0.01)
    assert results[-1].info["valid"] and results[-1].info["thresholdC"] == 2.0
    assert session.paused and session.running()
    session.close()
    assert not session.running()


def testInvalidFramesAreCounted(tmp_path):
    frames = makeFrames(3)
    frames[0].temps[:] = -30.0
    session = makeSession(tmp_path)
    session.startClip(frames)
    first = session.step()
    assert not first.info["valid"] and first.detections == []
    assert session.step().stats["invalid"] == 1


def testSettingsChangeAppliesFromTheNextFrame(tmp_path):
    session = makeSession(tmp_path)
    session.startClip(makeFrames())
    assert len(session.step().detections) == 1
    assert session.setSettings({"minDeltaC": 10.0}, {}) is None
    assert session.step().detections == []
    session.setSettings({"minDeltaC": 2.0}, {"confirmHits": 2})
    assert session.step().detections[0].trackId == 1


def testSettingsChangeWhilePausedRerunsTheSameFrame(tmp_path):
    frames = makeFrames()
    session = makeSession(tmp_path)
    session.startClip(frames)
    session.step()
    shown = session.stepOnce()
    assert session.paused and shown.frame.seq == frames[1].seq
    for _ in range(4):
        again = session.setSettings({"minDeltaC": 2.5}, {})
        assert again.frame.seq == frames[1].seq
        assert again.detections[0].trackId is None
        assert again.stats["frames"] == 2
    assert session.setSettings({"minDeltaC": 10.0}, {}).detections == []
    assert session.setSettings({"polarity": "cold"}, {}).detections == []
    assert session.setSettings({"minDeltaC": 2.0, "polarity": "hot"}, {"confirmHits": 2}).detections[0].trackId == 1
    with pytest.raises(ValueError):
        session.setSettings({"polarity": "sideways"}, {})


def testPauseStepSeekAndLoop(tmp_path):
    frames = makeFrames()
    session = makeSession(tmp_path)
    session.startClip(frames)
    session.setPaused(True)
    assert not session.wantsStep() and session.step() is None
    assert session.stepOnce().stats["index"] == 0
    jumped = session.seek(5)
    assert jumped.frame.seq == frames[5].seq and jumped.stats["index"] == 5
    assert jumped.detections[0].trackId is None
    assert session.stepOnce().stats["index"] == 6
    assert session.seek(99).stats["index"] == 7
    assert session.stepOnce() is None
    session.setLoop(True)
    assert session.stepOnce().stats["index"] == 0
    session.setLoop(False)
    session.seek(7)
    session.setPaused(False)
    assert session.wantsStep()
    assert session.step().stats["index"] == 0


def testPacingFollowsTheFrameTimesAndTheSpeed(tmp_path):
    session = makeSession(tmp_path)
    session.startClip(makeFrames())
    assert session.delayS() == 0.0
    session.step()
    assert session.delayS() == 0.0
    session.setSpeed(1.0)
    session.step()
    assert 0.0 < session.delayS() <= FRAME_S
    session.setSpeed(0.5)
    session.step()
    assert FRAME_S < session.delayS() <= 2 * FRAME_S


def testRecorderWritesWhenRecordingIsOn(tmp_path):
    frames = makeFrames()
    session = makeSession(tmp_path)
    session.startStream(iter(frames))
    assert session.status()["canRecord"]
    session.step()
    session.step()
    session.startRecording("pool 10 m")
    assert session.status()["recording"].startswith("pool_10_m_")
    assert not (tmp_path / "recordings").exists()
    for _ in range(3):
        result = session.step()
    assert result.stats["recorded"] == 3
    session.addMarker(50.2, "person at 10 m")
    session.stopRecording()
    assert session.status()["recording"] is None
    session.step()
    folders = list((tmp_path / "recordings").iterdir())
    assert len(folders) == 1
    back = list(replayFrames(folders[0]))
    assert [f.seq for f in back] == [f.seq for f in frames[2:5]]
    assert np.array_equal(back[0].temps, frames[2].temps)
    assert readMarkers(folders[0]) == [(50.2, "person at 10 m")]
    session.close()


def testStoppingTheSourceClosesTheRecording(tmp_path):
    session = makeSession(tmp_path)
    session.startStream(iter(makeFrames()))
    session.startRecording()
    session.step()
    session.stop()
    folder = next((tmp_path / "recordings").iterdir())
    assert folder.name.startswith("oakt_")
    assert json.loads((folder / "meta.json").read_text())["frames"] == 1
    assert "recording saved" in session.status()["message"]


def testRecordingAndMarkersNeedALiveSource(tmp_path):
    session = makeSession(tmp_path)
    with pytest.raises(ValueError):
        session.startRecording("x")
    session.startClip(makeFrames())
    with pytest.raises(ValueError):
        session.startRecording("x")
    with pytest.raises(ValueError):
        session.addMarker(1.0, "x")
    assert not (tmp_path / "recordings").exists()


def testStreamIdleAndEnd(tmp_path):
    frames = makeFrames(1)
    session = makeSession(tmp_path)
    session.startStream(iter([None, frames[0]]), label="fake")
    assert session.step() is None and session.running()
    assert session.step().frame.seq == frames[0].seq
    assert session.step() is None
    assert not session.running() and not session.wantsStep()
    assert session.status()["message"] == "the source ended"


def testStreamErrorStopsTheSession(tmp_path):
    def broken():
        raise RuntimeError("Cannot find any device with given deviceInfo")
        yield

    session = makeSession(tmp_path)
    session.startStream(broken(), kind="live", label="live 169.254.1.222")
    with pytest.raises(RuntimeError, match="camera error: Cannot find any device"):
        session.step()
    assert not session.running()
    session.startClip(makeFrames())
    assert len(session.step().detections) == 1


def testReplayAndSamplesSources(tmp_path):
    frames = makeFrames()
    session = makeSession(tmp_path)
    session.startStream(iter(frames))
    session.startRecording("pool")
    for _ in frames:
        session.step()
    session.addMarker(frames[4].tHost, "person at 10 m")
    session.stop()
    name = next((tmp_path / "recordings").iterdir()).name

    session.startReplay(name)
    assert session.status()["label"] == f"replay {name}" and session.status()["count"] == 8
    assert session.seek(3).stats["marker"] is None
    assert session.seek(4).stats["marker"] == "person at 10 m"
    assert np.array_equal(session.seek(6).frame.temps, frames[6].temps)
    with pytest.raises(ValueError):
        session.startReplay("missing")
    assert session.status()["kind"] == "replay"
    session.stop()

    samples = tmp_path / "survey" / "samples"
    samples.mkdir(parents=True)
    for i in range(3):
        np.save(samples / f"{i:04d}_thermal.npy", frames[i].temps.astype(np.float16))
    session.startSamples(samples)
    assert session.status()["label"] == "samples survey" and session.status()["count"] == 3
    assert len(session.step().detections) == 1
    with pytest.raises(ValueError):
        session.startSamples(tmp_path / "empty")
    session.close()


def testSurveySamples(tmp_path):
    if not any((SURVEY_DIR / "samples").glob("*_thermal.npy")):
        pytest.skip("survey samples are not on this machine")
    session = makeSession(tmp_path)
    session.startSamples(SURVEY_DIR)
    results = [session.step() for _ in range(session.status()["count"])]
    assert results[-1].stats["invalid"] == 5
    assert sum(len(r.detections) for r in results) == 421


def testSaveLocalKeepsOnlyWhatDiffers(tmp_path):
    localPath = tmp_path / "local.json"
    localPath.write_text(json.dumps({"recordingsDir": "D:/rec", "thermal": {"scoreSpanC": 5.0, "kSigma": 9.0},
                                     "tracker": {"gateDeg": 9.0}}))
    config = loadConfig(localPath=localPath)
    config["thermal"].update({"kSigma": 4.0, "minDeltaC": 1.5, "maxElDeg": 10.0})
    config["tracker"]["gateDeg"] = 3.0
    saveLocal(config, localPath=localPath)
    assert json.loads(localPath.read_text()) == {
        "recordingsDir": "D:/rec", "thermal": {"scoreSpanC": 5.0, "minDeltaC": 1.5, "maxElDeg": 10.0}}
    assert loadConfig(localPath=localPath)["thermal"] == config["thermal"]
    saveLocal(json.loads(DEFAULT_PATH.read_text()), localPath=tmp_path / "new.json")
    assert json.loads((tmp_path / "new.json").read_text()) == {}


def testSessionAndMobiusNeedNoQt():
    code = ("import sys, pkgutil, importlib, mobius, app.session, app.settings\n"
            "for m in pkgutil.walk_packages(mobius.__path__, 'mobius.'):\n"
            "    if m.name not in ('mobius.sources.oakt', 'mobius.sources.oak4'):\n"
            "        importlib.import_module(m.name)\n"
            "bad = [n for n in sys.modules if n.split('.')[0] in ('PySide6', 'shiboken6', 'depthai')]\n"
            "assert not bad, bad\n"
            "assert not any(n.startswith('app.') and n not in ('app.session', 'app.settings') for n in sys.modules)\n")
    done = subprocess.run([sys.executable, "-c", code], cwd=REPO_DIR, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
