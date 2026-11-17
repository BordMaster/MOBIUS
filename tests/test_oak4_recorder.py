import json
import time
from pathlib import Path

import cv2
import numpy as np
import pytest

from mobius.config import loadConfig
from mobius.recorder import COLOR_FILE, DEPTH_FILE, FRAMES_FILE, LIDAR, MARKERS_FILE, META_FILE, OAK4, Recorder
from mobius.sources.frame import Oak4Frame, ThermalFrame
from mobius.sources.replay import (LidarRecording, Oak4Recording, Recording, openRecording, readMarkers, readMeta,
                                   recordingSensor, replayFrames)
from mobius.sources.samples import oak4SampleFrames

CONFIG = loadConfig(localPath=None)
SURVEY = Path(__file__).resolve().parents[1] / "data" / "surveys" / "oak4_survey_20261105_152258"
NN_SIZE = (512, 384)
BUDGET_BYTES_PER_S = 6e6


def makeColor(i, shape=(270, 480)):
    y, x = np.mgrid[0:shape[0], 0:shape[1]]
    image = np.stack([(x // 4 + i * 3) % 256, (y // 2) % 256, np.full(shape, 40 + i)], axis=2).astype(np.uint8)
    cv2.rectangle(image, (100 + 5 * i, 80), (160 + 5 * i, 200), (255, 255, 255), -1)
    return image


def makeDepth(i, shape=(200, 320)):
    depth = ((np.arange(shape[0] * shape[1]).reshape(shape) * 13 + i * 977) % 65536).astype(np.uint16)
    depth[:20] = 0
    return depth


def makeDetections(i):
    return [{"label": "person", "confidence": round(0.5 + i / 100, 4), "box": [0.4, 0.3, 0.5 + i / 1000, 0.71234]},
            {"label": "sports ball", "confidence": 0.2, "box": [0.0, 0.0, 1.0, 1.0]}]


# depth on every second frame, no network result on frame 3, an empty one on frame 4
def makeFrames(count=6):
    frames = []
    tHost = 5123.456789012345
    for i in range(count):
        tHost += [0.1, 0.0987654321, 0.21][i % 3]
        depth = makeDepth(i) if i % 2 == 0 else None
        detections = None if i == 3 else ([] if i == 4 else makeDetections(i))
        frames.append(Oak4Frame(200 + i, tHost, 77.5 + i / 10, makeColor(i), depth, detections, NN_SIZE,
                                77.504 + i / 10 if depth is not None else None, None if i == 3 else 77.5 + i / 10))
    return frames


def record(tmp_path, frames, markers=(), camera=None):
    recorder = Recorder("dock", CONFIG, sensor=OAK4, depthaiVersion="3.12.0", root=tmp_path, camera=camera)
    for frame in frames:
        recorder.add(frame)
    for tHost, note in markers:
        recorder.addMarker(tHost, note)
    recorder.close()
    return recorder


def assertSameFrame(a, b):
    assert (b.seq, b.tHost, b.tDevice, b.tDepth, b.tDet) == (a.seq, a.tHost, a.tDevice, a.tDepth, a.tDet)
    assert b.detections == a.detections and b.nnSize == a.nnSize
    assert b.color.shape == a.color.shape and b.color.dtype == np.uint8
    # color is JPEG, so close but not identical; depth is PNG, so identical
    assert np.abs(b.color.astype(int) - a.color.astype(int)).mean() < 4.0
    if a.depth is None:
        assert b.depth is None
    else:
        assert b.depth.dtype == np.uint16 and np.array_equal(a.depth, b.depth)


def testRoundTripGivesTheSameFramesBack(tmp_path):
    frames = makeFrames()
    recorder = record(tmp_path, frames)
    back = list(replayFrames(recorder.folder))
    assert len(back) == len(frames) == recorder.count
    for a, b in zip(frames, back):
        assertSameFrame(a, b)
    assert recorder.depthFrames == 3 and recorder.dropped == 0 and recorder.error is None


def testFolderLayoutAndMeta(tmp_path):
    frames = makeFrames()
    camera = {"address": "169.254.7.7", "streams": ["color", "depth", "nn"], "nnSize": [512, 384]}
    recorder = record(tmp_path, frames, [(5124.0, "person at 10 m")], camera)
    folder = recorder.folder
    assert folder.parent == tmp_path and folder.name.startswith("dock_")
    assert {p.name for p in folder.iterdir()} == {COLOR_FILE, DEPTH_FILE, FRAMES_FILE, META_FILE, MARKERS_FILE}
    meta = readMeta(folder)
    assert meta["sensor"] == "oak4" and recordingSensor(folder) == "oak4"
    assert meta["frames"] == 6 and meta["depthFrames"] == 3 and meta["dropped"] == 0 and meta["error"] is None
    assert meta["colorShape"] == [270, 480, 3] and meta["depthShape"] == [200, 320] and meta["nnSize"] == [512, 384]
    assert meta["jpegQuality"] == CONFIG["oak4"]["jpegQuality"] and meta["depthaiVersion"] == "3.12.0"
    assert meta["camera"] == camera and meta["config"] == CONFIG and meta["tHostStart"] == frames[0].tHost
    sizes = (folder / COLOR_FILE).stat().st_size + (folder / DEPTH_FILE).stat().st_size
    assert meta["bytes"] == sizes == recorder.bytes
    rows = (folder / FRAMES_FILE).read_text().splitlines()
    assert rows[0] == "seq,tHost,tDevice,colorStart,colorBytes,depthStart,depthBytes,tDepth,tDet,detections"
    assert len(rows) == 7
    assert readMarkers(folder) == [(5124.0, "person at 10 m")]
    # the color file is plain JPEGs back to back: the first one opens as a file by itself
    first = np.frombuffer((folder / COLOR_FILE).read_bytes()[:int(rows[1].split(",")[4])], np.uint8)
    assert first[:2].tolist() == [0xFF, 0xD8] and cv2.imdecode(first, cv2.IMREAD_COLOR).shape == (270, 480, 3)


def testAnyFrameByNumber(tmp_path):
    frames = makeFrames()
    recording = openRecording(record(tmp_path, frames).folder)
    assert isinstance(recording, Oak4Recording) and len(recording) == 6
    for i in (4, 0, 5, 3, 1, 2):
        assertSameFrame(frames[i], recording[i])
    with pytest.raises(IndexError):
        recording[6]
    recording.close()
    assert len(recording) == 0


def testColorOnlyRecordingReplays(tmp_path):
    frames = [Oak4Frame(i, 10.0 + i / 10, None, makeColor(i)) for i in range(3)]
    recorder = record(tmp_path, frames)
    back = list(replayFrames(recorder.folder))
    assert [(f.seq, f.tDevice, f.depth, f.detections, f.nnSize) for f in back] == [(i, None, None, None, None) for i in range(3)]
    assert (recorder.folder / DEPTH_FILE).stat().st_size == 0 and readMeta(recorder.folder)["depthShape"] is None


def testNoFramesMakesNoFolder(tmp_path):
    recorder = Recorder("nocamera", CONFIG, sensor=OAK4, root=tmp_path / "recordings")
    recorder.addMarker(1.0, "early")
    recorder.close()
    assert not (tmp_path / "recordings").exists()


def testMarkerBeforeTheFirstFrameIsKept(tmp_path):
    recorder = Recorder("dock", CONFIG, sensor=OAK4, root=tmp_path)
    recorder.addMarker(9.5, "empty scene")
    recorder.add(makeFrames(1)[0])
    recorder.addMarker(11.0, "person at 5 m")
    recorder.close()
    assert readMarkers(recorder.folder) == [(9.5, "empty scene"), (11.0, "person at 5 m")]


def waitFor(check, timeoutS=5.0):
    tEnd = time.monotonic() + timeoutS
    while not check() and time.monotonic() < tEnd:
        time.sleep(0.01)
    assert check()


def testFilesAreUsableBeforeClose(tmp_path):
    frames = makeFrames()
    recorder = Recorder("crash", CONFIG, sensor=OAK4, root=tmp_path)
    for frame in frames[:4]:
        recorder.add(frame)
    waitFor(lambda: recorder.count == 4)
    back = list(replayFrames(recorder.folder))
    recorder.close()
    assert [f.seq for f in back] == [f.seq for f in frames[:4]]


def testCutOffLastFrameIsLeftOut(tmp_path):
    frames = makeFrames()
    for name, kept in ((COLOR_FILE, 5), (DEPTH_FILE, 4)):
        folder = record(tmp_path / name, frames).folder
        with open(folder / name, "r+b") as f:
            f.truncate((folder / name).stat().st_size - 10)
        assert [f.seq for f in replayFrames(folder)] == [f.seq for f in frames[:kept]]


def testAddNeverWaitsForTheDisk(tmp_path, monkeypatch):
    monkeypatch.setattr("mobius.recorder.WRITE_QUEUE", 3)
    recorder = Recorder("slow", CONFIG, sensor=OAK4, root=tmp_path)
    write = recorder.writeStereo

    def slowWrite(frame):
        time.sleep(0.15)
        write(frame)
    recorder.writeStereo = slowWrite
    frames = makeFrames(12)
    t = time.monotonic()
    for frame in frames:
        recorder.add(frame)
    assert time.monotonic() - t < 0.1
    recorder.close()
    meta = readMeta(recorder.folder)
    assert 3 <= meta["frames"] <= 5 and meta["frames"] + meta["dropped"] == 12 and meta["error"] is None
    back = list(replayFrames(recorder.folder))
    assert len(back) == meta["frames"] and back[0].seq == frames[0].seq


def testWriteErrorStopsTheRecordingNotTheRun(tmp_path):
    recorder = Recorder("full", CONFIG, sensor=OAK4, root=tmp_path)
    write = recorder.writeStereo

    def failingWrite(frame):
        if recorder.count >= 2:
            raise OSError("No space left on device")
        write(frame)
    recorder.writeStereo = failingWrite
    for frame in makeFrames(6):
        recorder.add(frame)
    recorder.close()
    assert str(recorder.error) == "No space left on device" and recorder.count == 2 and recorder.dropped == 4
    meta = readMeta(recorder.folder)
    assert meta["error"] == "No space left on device" and meta["frames"] == 2
    assert len(list(replayFrames(recorder.folder))) == 2


def testEachReaderRefusesTheOtherSensors(tmp_path):
    stereo = record(tmp_path / "a", makeFrames(2)).folder
    thermal = Recorder("room", CONFIG, root=tmp_path / "b")
    thermal.add(ThermalFrame(0, 1.0, None, np.full((192, 256), 25.0, np.float32)))
    thermal.close()
    assert isinstance(openRecording(thermal.folder), Recording)
    with pytest.raises(ValueError, match="oak4 recording"):
        Recording(stereo)
    with pytest.raises(ValueError, match="oak4 recording"):
        LidarRecording(stereo)
    with pytest.raises(ValueError, match="oakt recording, not an OAK 4 one"):
        Oak4Recording(thermal.folder)
    lidar = Recorder("pool", CONFIG, sensor=LIDAR, root=tmp_path / "c")
    assert lidar.sensor == "mid40"
    with pytest.raises(ValueError):
        Recorder("x", CONFIG, sensor="gps", root=tmp_path)


def testSampleLoader(tmp_path):
    samples = tmp_path / "samples"
    samples.mkdir()
    for i in (2, 0):
        cv2.imwrite(str(samples / f"{i:04d}_rgb.jpg"), makeColor(i))
    np.save(samples / "0002_depth_mm.npy", makeDepth(2))
    np.save(samples / "0001_depth_mm.npy", makeDepth(1))
    for folder in (tmp_path, samples):
        frames = list(oak4SampleFrames(folder))
        assert [(f.seq, f.tHost, f.tDevice, f.detections) for f in frames] == [(0, 0.0, None, None), (2, 2.0, None, None)]
        assert frames[0].depth is None and np.array_equal(frames[1].depth, makeDepth(2))
        assert frames[1].color.shape == (270, 480, 3)


# On the real survey images: one second of recording (10 color frames, depth on every
# second one) has to stay under the budget, and the survey depth must come back exactly.
def testSurveyImagesStayUnderTheSizeBudget(tmp_path):
    frames = list(oak4SampleFrames(SURVEY)) if SURVEY.is_dir() else []
    frames = [f for f in frames if f.depth is not None][:10]
    if len(frames) < 10:
        pytest.skip("OAK 4 survey samples not on this machine")
    depths = [f.depth for f in frames]
    for i, frame in enumerate(frames):
        frame.depth = depths[i] if i % CONFIG["oak4"]["depthEvery"] == 0 else None
    recorder = record(tmp_path, frames)
    assert recorder.count == 10 and recorder.depthFrames == 5
    assert recorder.bytes < BUDGET_BYTES_PER_S
    back = list(replayFrames(recorder.folder))
    assert back[0].color.shape == (1080, 1920, 3) and np.array_equal(back[0].depth, depths[0])
    print(f"one second of survey images: {recorder.bytes / 1e6:.2f} MB")
