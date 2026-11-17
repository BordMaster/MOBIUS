import json
import time

import numpy as np
import pytest

from mobius.recorder import FRAMES_FILE, MARKERS_FILE, META_FILE, THERMAL_FILE, Recorder
from mobius.sources.frame import ThermalFrame
from mobius.sources.replay import Recording, findRecording, paceFrames, readMarkers, readMeta, replayFrames
from mobius.sources.samples import sampleFrames

SHAPE = (192, 256)
CONFIG = {"oakt": {"ip": "169.254.1.222"}, "thermal": {"kSigma": 4.0}}


def makeFrames(count=7):
    rng = np.random.default_rng(3)
    frames = []
    tHost = 81234.56789012345
    for i in range(count):
        tHost += [0.058, 0.0612345678, 0.65][i % 3]
        temps = (25 + 5 * rng.standard_normal(SHAPE)).astype(np.float16).astype(np.float32)
        tDevice = None if i == 2 else 12.000001 + i / 16
        frames.append(ThermalFrame(100 + i * 2, tHost, tDevice, temps))
    return frames


def record(tmp_path, frames, markers=()):
    recorder = Recorder("pool", CONFIG, depthaiVersion="3.12.0", root=tmp_path)
    for frame in frames:
        recorder.add(frame)
    for tHost, note in markers:
        recorder.addMarker(tHost, note)
    recorder.close()
    return recorder.folder


def testRoundTripGivesIdenticalArraysAndTimestamps(tmp_path):
    frames = makeFrames()
    folder = record(tmp_path, frames)
    back = list(replayFrames(folder))
    assert len(back) == len(frames)
    for a, b in zip(frames, back):
        assert b.seq == a.seq
        assert b.tHost == a.tHost
        assert b.tDevice == a.tDevice
        assert b.temps.dtype == np.float32
        assert np.array_equal(a.temps, b.temps)


def testFolderLayoutAndMeta(tmp_path):
    frames = makeFrames(4)
    folder = record(tmp_path, frames)
    assert folder.parent == tmp_path
    assert folder.name.startswith("pool_")
    assert {p.name for p in folder.iterdir()} == {THERMAL_FILE, FRAMES_FILE, META_FILE, MARKERS_FILE}
    meta = readMeta(folder)
    assert meta["sensor"] == "oakt"
    assert meta["frameShape"] == list(SHAPE)
    assert meta["frames"] == 4
    assert meta["depthaiVersion"] == "3.12.0"
    assert meta["config"] == CONFIG
    assert meta["startTime"]
    assert meta["tHostStart"] == frames[0].tHost
    raw = np.memmap(folder / THERMAL_FILE, dtype=np.float16, mode="r").reshape((-1, *SHAPE))
    assert raw.shape[0] == 4
    assert np.array_equal(raw[3].astype(np.float32), frames[3].temps)
    del raw


def testMarkers(tmp_path):
    markers = [(81235.5, "person at 10 m"), (81240.25, 'note with, a comma and "quotes"')]
    folder = record(tmp_path, makeFrames(2), markers)
    assert readMarkers(folder) == markers


def testFilesAreUsableBeforeClose(tmp_path):
    frames = makeFrames(3)
    recorder = Recorder("crash", CONFIG, root=tmp_path)
    for frame in frames:
        recorder.add(frame)
    back = list(replayFrames(recorder.folder))
    recorder.close()
    assert [f.seq for f in back] == [f.seq for f in frames]
    assert np.array_equal(back[2].temps, frames[2].temps)


def testCutOffLastFrameIsIgnored(tmp_path):
    frames = makeFrames(3)
    folder = record(tmp_path, frames)
    with open(folder / THERMAL_FILE, "r+b") as f:
        f.truncate(SHAPE[0] * SHAPE[1] * 2 * 2 + 1000)
    assert [f.seq for f in replayFrames(folder)] == [f.seq for f in frames[:2]]


def testNoFramesMakesNoFolder(tmp_path):
    root = tmp_path / "recordings"
    recorder = Recorder("nocamera", CONFIG, root=root)
    assert not root.exists()
    recorder.close()
    assert not root.exists()
    assert readMarkers(recorder.folder) == []


def testFolderAppearsOnFirstFrame(tmp_path):
    root = tmp_path / "recordings"
    recorder = Recorder("pool", CONFIG, root=root)
    recorder.addMarker(1.5, "before the first frame")
    assert not root.exists()
    recorder.add(makeFrames(1)[0])
    assert (recorder.folder / META_FILE).exists()
    recorder.addMarker(2.5, "after")
    recorder.close()
    assert readMarkers(recorder.folder) == [(1.5, "before the first frame"), (2.5, "after")]


def testRecordingWithNoFrameDataReplaysNothing(tmp_path):
    folder = record(tmp_path, makeFrames(1))
    with open(folder / THERMAL_FILE, "r+b") as f:
        f.truncate(0)
    assert list(replayFrames(folder)) == []


def testRecorderUsesRecordingsDirFromConfig(tmp_path):
    recorder = Recorder("pool", {**CONFIG, "recordingsDir": str(tmp_path / "elsewhere")})
    recorder.add(makeFrames(1)[0])
    recorder.close()
    assert recorder.folder.parent == tmp_path / "elsewhere"
    assert findRecording(recorder.folder.name, tmp_path / "elsewhere") == recorder.folder
    assert findRecording(recorder.folder, tmp_path / "unused") == recorder.folder
    assert findRecording("missing", tmp_path / "elsewhere") is None


def testWrongShapeIsRejected(tmp_path):
    recorder = Recorder("shape", CONFIG, root=tmp_path)
    recorder.add(ThermalFrame(0, 1.0, None, np.zeros(SHAPE, np.float32)))
    with pytest.raises(ValueError):
        recorder.add(ThermalFrame(1, 2.0, None, np.zeros((10, 10), np.float32)))
    recorder.close()


def testPacedReplayFollowsRecordedTimes(tmp_path):
    frames = [ThermalFrame(i, 500.0 + i * 0.05, None, np.zeros((4, 4), np.float32)) for i in range(4)]
    tStart = time.monotonic()
    back = list(paceFrames(iter(frames)))
    elapsed = time.monotonic() - tStart
    assert [f.seq for f in back] == [0, 1, 2, 3]
    assert 0.14 <= elapsed < 1.0


def testSampleLoader(tmp_path):
    samples = tmp_path / "samples"
    samples.mkdir()
    for i in (2, 0, 1):
        np.save(samples / f"{i:04d}_thermal.npy", np.full(SHAPE, 20.0 + i, np.float16))
    (samples / "0000_rgb.jpg").write_bytes(b"")
    for folder in (tmp_path, samples):
        frames = list(sampleFrames(folder))
        assert [f.seq for f in frames] == [0, 1, 2]
        assert [f.tHost for f in frames] == [0.0, 1.0, 2.0]
        assert all(f.tDevice is None for f in frames)
        assert frames[2].temps.dtype == np.float32
        assert frames[2].temps.shape == SHAPE
        assert float(frames[2].temps[0, 0]) == 22.0


def testRecordingGivesAnyFrameByNumber(tmp_path):
    frames = makeFrames()
    recording = Recording(record(tmp_path, frames))
    assert len(recording) == len(frames)
    for i in (5, 0, 6, 2):
        assert recording[i].seq == frames[i].seq
        assert recording[i].tHost == frames[i].tHost
        assert recording[i].tDevice == frames[i].tDevice
        assert np.array_equal(recording[i].temps, frames[i].temps)
    with pytest.raises(IndexError):
        recording[len(frames)]
    recording.close()
    assert len(recording) == 0
