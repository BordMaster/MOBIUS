import json
from pathlib import Path

import numpy as np
import pytest

from mobius import specs
from mobius.config import DEFAULT_PATH
from mobius.detectors.thermal import ThermalDetector
from mobius.geometry import pixelToBearing
from mobius.sources.frame import ThermalFrame
from mobius.sources.samples import sampleFrames

SETTINGS = json.loads(DEFAULT_PATH.read_text())["thermal"]
SURVEY_DIR = Path(__file__).resolve().parents[1] / "data" / "surveys" / "oakt_survey_20261105_152715"
W = specs.OAKT_THERMAL_WIDTH
H = specs.OAKT_THERMAL_HEIGHT
BACKGROUND_C = 27.0
NOISE_C = 0.05
BLOB_X, BLOB_Y = 180, 60


def makeFrame(blobs=(), background=BACKGROUND_C, seed=1):
    rng = np.random.default_rng(seed)
    temps = (background + NOISE_C * rng.standard_normal((H, W))).astype(np.float32)
    for x, y, size, deltaC in blobs:
        temps[y:y + size, x:x + size] += deltaC
    return ThermalFrame(0, 100.0, None, temps)


def makeDetector(**changes):
    return ThermalDetector({**SETTINGS, **changes})


def bearing(x, y):
    return pixelToBearing(x, y, W, H, specs.OAKT_THERMAL_HFOV_DEG, specs.OAKT_THERMAL_VFOV_DEG)


def boxCenter(det):
    x, y, w, h = det.extra["boxPx"]
    return x + w / 2, y + h / 2


def testFindsWarmBlobAtTheRightBearing():
    detector = makeDetector()
    found = detector.detect(makeFrame([(BLOB_X, BLOB_Y, 2, 3.0)]))
    assert detector.info["valid"]
    assert len(found) == 1
    det = found[0]
    az, el = bearing(BLOB_X + 1, BLOB_Y + 1)
    assert det.azDeg == pytest.approx(az, abs=0.5)
    assert det.elDeg == pytest.approx(el, abs=0.5)
    assert det.sensor == "oakt"
    assert det.tHost == 100.0
    assert det.rangeM is None
    assert det.trackId is None
    assert 0.0 <= det.score <= 1.0
    assert det.widthDeg > 0 and det.heightDeg > 0
    assert det.extra["areaPx"] == 4
    assert det.extra["boxPx"] == [BLOB_X, BLOB_Y, 2, 2]
    assert det.extra["peakDeltaC"] == pytest.approx(3.0, abs=0.3)
    assert det.extra["peakTempC"] == pytest.approx(BACKGROUND_C + 3.0, abs=0.3)
    json.dumps(det.toDict())


def testFindsSinglePixelBlob():
    found = makeDetector().detect(makeFrame([(40, 150, 1, 3.0)]))
    assert len(found) == 1
    assert found[0].extra["boxPx"] == [40, 150, 1, 1]


def testWarmupFrameIsInvalid():
    detector = makeDetector()
    frame = makeFrame([(BLOB_X, BLOB_Y, 2, 29.0)], background=-30.0)
    assert detector.detect(frame) == []
    assert detector.info["valid"] is False


def testNoiseOnlyFrameGivesNothing():
    detector = makeDetector()
    for seed in range(5):
        assert detector.detect(makeFrame(seed=seed)) == []
        assert detector.info["valid"] is True


def testColdPolarityFindsColdAndIgnoresHot():
    frame = makeFrame([(BLOB_X, BLOB_Y, 2, 3.0), (60, 120, 2, -3.0)])
    found = makeDetector(polarity="cold").detect(frame)
    assert len(found) == 1
    assert found[0].extra["boxPx"] == [60, 120, 2, 2]
    assert found[0].extra["peakDeltaC"] < 0
    assert makeDetector(polarity="hot").detect(frame)[0].extra["boxPx"] == [BLOB_X, BLOB_Y, 2, 2]
    assert len(makeDetector(polarity="both").detect(frame)) == 2


def testUnknownPolarityIsRejected():
    with pytest.raises(ValueError):
        makeDetector(polarity="warm")


def testAreaLimits():
    frame = makeFrame([(BLOB_X, BLOB_Y, 2, 3.0), (60, 120, 6, 3.0)])
    assert len(makeDetector().detect(frame)) == 2
    assert [d.extra["areaPx"] for d in makeDetector(maxAreaPx=10).detect(frame)] == [4]
    assert [d.extra["areaPx"] for d in makeDetector(minAreaPx=5).detect(frame)] == [36]


def testElevationLimits():
    frame = makeFrame([(BLOB_X, 20, 2, 3.0), (BLOB_X, 170, 2, 3.0)])
    assert len(makeDetector().detect(frame)) == 2
    upper = makeDetector(minElDeg=0.0).detect(frame)
    assert len(upper) == 1 and upper[0].elDeg > 0
    lower = makeDetector(maxElDeg=0.0).detect(frame)
    assert len(lower) == 1 and lower[0].elDeg < 0


def testThresholdFollowsTheSettings():
    frame = makeFrame([(BLOB_X, BLOB_Y, 2, 3.0)])
    assert makeDetector(minDeltaC=4.0).detect(frame) == []
    weak = makeDetector().detect(frame)[0]
    strong = makeDetector().detect(makeFrame([(BLOB_X, BLOB_Y, 2, 5.0)]))[0]
    assert strong.score > weak.score


@pytest.mark.skipif(not (SURVEY_DIR / "samples").is_dir(), reason="survey samples are not on this machine")
def testSurveySamples():
    detector = makeDetector()
    frames = {frame.seq: frame for frame in sampleFrames(SURVEY_DIR)}
    for seq in range(5):
        assert detector.detect(frames[seq]) == []
        assert detector.info["valid"] is False
    found = detector.detect(frames[10])
    assert detector.info["valid"] is True
    distances = [np.hypot(x - 227, y - 36) for x, y in map(boxCenter, found)]
    assert min(distances) <= 10
