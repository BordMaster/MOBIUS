import json

import numpy as np
import pytest

from mobius.recorder import FRAMES_FILE, LIDAR, MARKERS_FILE, META_FILE, POINTS_FILE, Recorder
from mobius.sources.frame import LIDAR_POINT_DTYPE, LidarFrame, ThermalFrame, lidarPoints, lidarRaw
from mobius.sources.replay import (LidarRecording, Recording, openRecording, readMarkers, readMeta, recordingSensor,
                                   replayFrames)
from mobius.sources.samples import lidarSampleFrames

CONFIG = {"mid40": {"sensorIp": "192.168.1.67"}, "lidar": {"windowS": 1.0}}
COUNTS = [40, 0, 7, 120, 1]


def makeRaw(n, seed):
    rng = np.random.default_rng(seed)
    raw = np.empty(n, LIDAR_POINT_DTYPE)
    raw["x"] = rng.integers(1000, 260000, n)
    raw["y"] = rng.integers(-90000, 90000, n)
    raw["z"] = rng.integers(-5000, 90000, n)
    raw["refl"] = rng.integers(0, 256, n)
    return raw


def makeFrames():
    frames = []
    tHost = 81234.56789012345
    for i, n in enumerate(COUNTS):
        tHost += [0.1, 0.1012345678, 0.35][i % 3]
        tDevice = None if i == 2 else 876.159461 + i / 10
        frames.append(LidarFrame(50 + i, tHost, tDevice, lidarPoints(makeRaw(n, i)), 10000 + i, n, 0x100 * i))
    return frames


def record(tmp_path, frames, markers=()):
    recorder = Recorder("pool", CONFIG, sensor=LIDAR, root=tmp_path)
    for frame in frames:
        recorder.add(frame)
    for tHost, note in markers:
        recorder.addMarker(tHost, note)
    recorder.close()
    return recorder.folder


def assertSameFrame(a, b):
    assert (b.seq, b.tHost, b.tDevice, b.nShots, b.nReturns, b.status) == (a.seq, a.tHost, a.tDevice, a.nShots,
                                                                         a.nReturns, a.status)
    assert b.points.dtype == np.float32 and b.points.shape == a.points.shape
    assert np.array_equal(a.points, b.points)


def testMmToMetresAndBackIsExact():
    raw = makeRaw(50000, 9)
    raw["x"][:4] = [0, 1, -1, 500000]
    assert np.array_equal(lidarRaw(lidarPoints(raw)), raw)
    assert lidarPoints(raw)[3].tolist() == pytest.approx([500.0, raw["y"][3] / 1000, raw["z"][3] / 1000, raw["refl"][3]])


def testRoundTripGivesIdenticalPointsAndTimestamps(tmp_path):
    frames = makeFrames()
    folder = record(tmp_path, frames)
    back = list(replayFrames(folder))
    assert len(back) == len(frames)
    for a, b in zip(frames, back):
        assertSameFrame(a, b)


def testFolderLayoutAndMeta(tmp_path):
    frames = makeFrames()
    folder = record(tmp_path, frames, [(81235.5, "person at 10 m")])
    assert folder.parent == tmp_path and folder.name.startswith("pool_")
    assert {p.name for p in folder.iterdir()} == {POINTS_FILE, FRAMES_FILE, META_FILE, MARKERS_FILE}
    meta = readMeta(folder)
    assert meta["sensor"] == "mid40" and recordingSensor(folder) == "mid40"
    assert meta["frames"] == len(COUNTS) and meta["points"] == sum(COUNTS)
    assert meta["pointBytes"] == 13 and meta["config"] == CONFIG
    assert meta["tHostStart"] == frames[0].tHost and meta["startTime"]
    assert (folder / POINTS_FILE).stat().st_size == 13 * sum(COUNTS)
    raw = np.memmap(folder / POINTS_FILE, dtype=LIDAR_POINT_DTYPE, mode="r")
    assert np.array_equal(raw[:COUNTS[0]], makeRaw(COUNTS[0], 0))
    del raw
    rows = (folder / FRAMES_FILE).read_text().splitlines()
    assert rows[0] == "seq,tHost,tDevice,nShots,nReturns,status,pointStart"
    assert [int(r.split(",")[-1]) for r in rows[1:]] == [0, 40, 40, 47, 167]
    assert readMarkers(folder) == [(81235.5, "person at 10 m")]


def testAnySliceByNumber(tmp_path):
    frames = makeFrames()
    recording = openRecording(record(tmp_path, frames))
    assert isinstance(recording, LidarRecording) and len(recording) == len(frames)
    for i in (3, 0, 4, 1, 2):
        assertSameFrame(frames[i], recording[i])
    with pytest.raises(IndexError):
        recording[len(frames)]
    recording.close()
    assert len(recording) == 0


def testFilesAreUsableBeforeClose(tmp_path):
    frames = makeFrames()
    recorder = Recorder("crash", CONFIG, sensor=LIDAR, root=tmp_path)
    for frame in frames[:3]:
        recorder.add(frame)
    back = list(replayFrames(recorder.folder))
    recorder.close()
    assert [f.seq for f in back] == [f.seq for f in frames[:3]]


def testCutOffLastSliceIsLeftOut(tmp_path):
    frames = makeFrames()
    folder = record(tmp_path, frames)
    with open(folder / POINTS_FILE, "r+b") as f:
        f.truncate(13 * 100 + 5)
    assert [f.seq for f in replayFrames(folder)] == [f.seq for f in frames[:3]]


def testNoSlicesMakesNoFolder(tmp_path):
    recorder = Recorder("nosensor", CONFIG, sensor=LIDAR, root=tmp_path / "recordings")
    recorder.addMarker(1.0, "early")
    recorder.close()
    assert not (tmp_path / "recordings").exists()


def testOnlyEmptySlicesStillReplay(tmp_path):
    empty = [LidarFrame(i, 10.0 + i, None, np.zeros((0, 4), np.float32), 10000, 0) for i in range(3)]
    back = list(replayFrames(record(tmp_path, empty)))
    assert [(f.seq, f.nShots, f.nReturns, f.points.shape) for f in back] == [(i, 10000, 0, (0, 4)) for i in range(3)]


def testUnknownShotCountSurvives(tmp_path):
    frame = LidarFrame(0, 5.0, None, lidarPoints(makeRaw(10, 1)), None, 10)
    assert list(replayFrames(record(tmp_path, [frame])))[0].nShots is None


def testEachReaderRefusesTheOtherSensor(tmp_path):
    lidarFolder = record(tmp_path / "a", makeFrames())
    thermal = Recorder("room", CONFIG, root=tmp_path / "b")
    thermal.add(ThermalFrame(0, 1.0, None, np.full((192, 256), 25.0, np.float32)))
    thermal.close()
    assert recordingSensor(thermal.folder) == "oakt"
    assert isinstance(openRecording(thermal.folder), Recording)
    assert next(replayFrames(thermal.folder)).temps.shape == (192, 256)
    with pytest.raises(ValueError, match="mid40 recording"):
        Recording(lidarFolder)
    with pytest.raises(ValueError, match="oakt recording"):
        LidarRecording(thermal.folder)
    with pytest.raises(ValueError):
        Recorder("x", CONFIG, sensor="oak4", root=tmp_path)


def testThermalRecordingFromBeforeTheLidarStillReplays(tmp_path):
    temps = (25 + np.arange(192 * 256).reshape((192, 256)) % 7).astype(np.float16)
    folder = tmp_path / "old_20261116_120000"
    folder.mkdir()
    (folder / "thermal.f16").write_bytes(temps.tobytes() * 2)
    (folder / "frames.csv").write_text("seq,tHost,tDevice\n7,100.5,12.25\n8,100.558,\n")
    (folder / "markers.csv").write_text("tHost,note\n100.52,person at 10 m\n")
    (folder / "meta.json").write_text(json.dumps({"sensor": "oakt", "frameShape": [192, 256], "dtype": "float16",
                                                  "startTime": "2026-11-16T12:00:00", "tHostStart": 100.5, "frames": 2,
                                                  "depthaiVersion": "3.12.0", "config": {}}))
    back = list(replayFrames(folder))
    assert [(f.seq, f.tHost, f.tDevice) for f in back] == [(7, 100.5, 12.25), (8, 100.558, None)]
    assert np.array_equal(back[1].temps, temps.astype(np.float32))
    assert readMarkers(folder) == [(100.52, "person at 10 m")]


def testLidarSampleLoader(tmp_path):
    samples = tmp_path / "samples"
    samples.mkdir()
    for i in (1, 0):
        np.save(samples / f"{i:04d}_cloud.npy", lidarPoints(makeRaw(30 + i, i)))
    (samples / "0000_front.png").write_bytes(b"")
    for folder in (tmp_path, samples):
        frames = list(lidarSampleFrames(folder))
        assert [f.seq for f in frames] == [0, 1]
        assert [f.tHost for f in frames] == [0.0, 1.0]
        assert [f.nReturns for f in frames] == [30, 31]
        assert all(f.nShots is None and f.tDevice is None for f in frames)
        assert np.array_equal(frames[1].points, lidarPoints(makeRaw(31, 1)))
