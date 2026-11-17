import json
from pathlib import Path

import numpy as np
import pytest

from mobius.config import DEFAULT_PATH
from mobius.detectors.lidar import LidarDetector
from mobius.geometry import xyzToBearing
from mobius.sources.frame import LidarFrame
from mobius.sources.samples import lidarSampleFrames

SETTINGS = json.loads(DEFAULT_PATH.read_text())["lidar"]
SURVEY_DIR = Path(__file__).resolve().parents[1] / "data" / "surveys" / "mid40_survey_20261110_152650"
SLICE_S = 0.125
T0 = 100.0


def makeDetector(**changes):
    return LidarDetector({**SETTINGS, **changes})


# n returns inside a box of the given size centred on (x, y, z)
def blob(x, y, z, n, size=0.2, refl=20, seed=1):
    rng = np.random.default_rng(seed)
    points = np.empty((n, 4), np.float32)
    points[:, :3] = np.array([x, y, z]) + (rng.random((n, 3)) - 0.5) * size
    points[:, 3] = refl
    return points


def wall(x, width, n=2000, seed=2):
    rng = np.random.default_rng(seed)
    points = np.empty((n, 4), np.float32)
    points[:, 0] = x + 0.02 * rng.standard_normal(n)
    points[:, 1] = (rng.random(n) - 0.5) * width
    points[:, 2] = rng.random(n) * 2.0
    points[:, 3] = 40
    return points


def makeFrame(*clouds, i=0, nShots=10000):
    points = np.concatenate(clouds) if clouds else np.zeros((0, 4), np.float32)
    return LidarFrame(i, T0 + i * SLICE_S, i * SLICE_S, points, nShots, len(points))


def testSmallGroupOverAnEmptySceneGivesOneDetection():
    detector = makeDetector()
    group = blob(20.0, -2.0, 0.5, 12)
    found = detector.detect(makeFrame(group))
    assert len(found) == 1
    det = found[0]
    az, el, rangeM = xyzToBearing(*group[:, :3].mean(axis=0))
    assert det.sensor == "mid40"
    assert det.tHost == T0
    assert det.azDeg == pytest.approx(az, abs=1e-3) and det.azDeg == pytest.approx(5.71, abs=0.3)
    assert det.elDeg == pytest.approx(el, abs=1e-3) and det.elDeg == pytest.approx(1.42, abs=0.3)
    assert det.rangeM == pytest.approx(rangeM, abs=1e-3) and det.rangeM == pytest.approx(20.1, abs=0.1)
    assert 0 < det.widthDeg < 1.0 and 0 < det.heightDeg < 1.0
    assert det.score == pytest.approx(12 / 20)
    assert det.trackId is None
    assert det.extra["nPoints"] == 12
    assert all(0 < e <= 0.2 for e in det.extra["extentM"])
    assert det.extra["minM"] == pytest.approx(group[:, :3].min(axis=0), abs=1e-3)
    assert det.extra["meanRefl"] == 20.0 and det.extra["maxRefl"] == 20 and det.extra["nRetro"] == 0
    json.dumps(det.toDict())
    assert detector.info == {"windowPoints": 12, "gatedPoints": 12, "shots": 10000, "returns": 12,
                             "returnFraction": 0.0012, "groups": 1, "droppedSmall": 0, "droppedSize": 0}


def testWideWallIsDroppedForSize():
    detector = makeDetector()
    found = detector.detect(makeFrame(wall(30.0, 10.0), blob(20.0, -2.0, 0.5, 12)))
    assert [d.extra["nPoints"] for d in found] == [12]
    assert detector.info["groups"] == 2 and detector.info["droppedSize"] == 1
    assert makeDetector(maxSizeM=20.0).detect(makeFrame(wall(30.0, 10.0)))[0].extra["nPoints"] == 2000


def testGroupUnderMinPointsIsDropped():
    detector = makeDetector()
    assert detector.detect(makeFrame(blob(20.0, 0.0, 0.0, 2))) == []
    assert detector.info["groups"] == 1 and detector.info["droppedSmall"] == 1
    assert len(makeDetector(minPoints=2).detect(makeFrame(blob(20.0, 0.0, 0.0, 2)))) == 1


def testPointsAddUpAcrossSlicesAndExpireAfterTheWindow():
    detector = makeDetector()
    one = [blob(40.0, 3.0, 0.2, 1, seed=i) for i in range(3)]
    assert detector.detect(makeFrame(one[0], i=0)) == []
    assert detector.detect(makeFrame(one[1], i=1)) == []
    found = detector.detect(makeFrame(one[2], i=2))
    assert len(found) == 1 and found[0].extra["nPoints"] == 3
    assert found[0].tHost == T0 + 2 * SLICE_S
    for i in range(3, 8):
        found = detector.detect(makeFrame(i=i))
        assert len(found) == 1 and found[0].extra["nPoints"] == 3
        assert detector.info["windowPoints"] == 3 and detector.info["returns"] == 0
    assert detector.detect(makeFrame(i=8)) == []
    assert detector.info["windowPoints"] == 2
    detector.detect(makeFrame(i=9))
    assert detector.info["windowPoints"] == 1
    detector.detect(makeFrame(i=10))
    assert detector.info["windowPoints"] == 0 and detector.info["groups"] == 0


def testScoreIsClippedAtOne():
    assert makeDetector().detect(makeFrame(blob(15.0, 0.0, 0.0, 60)))[0].score == 1.0


def testRetroReturnsAreCounted():
    group = np.concatenate([blob(25.0, 1.0, 0.3, 5, refl=200, seed=1), blob(25.0, 1.0, 0.3, 5, refl=150, seed=2),
                            blob(25.0, 1.0, 0.3, 5, refl=20, seed=3)])
    det = makeDetector().detect(makeFrame(group))[0]
    assert det.extra["nPoints"] == 15
    assert det.extra["nRetro"] == 5
    assert det.extra["maxRefl"] == 200
    assert det.extra["meanRefl"] == pytest.approx((5 * 200 + 5 * 150 + 5 * 20) / 15, abs=0.1)
    assert makeDetector(retroReflectivity=100).detect(makeFrame(group))[0].extra["nRetro"] == 10


def testRangeGate():
    frame = makeFrame(blob(0.5, 0.0, 0.0, 10), blob(20.0, 0.0, 0.0, 10), blob(130.0, 0.0, 0.0, 10))
    detector = makeDetector()
    found = detector.detect(frame)
    assert [round(d.rangeM) for d in found] == [20]
    assert detector.info["windowPoints"] == 30 and detector.info["gatedPoints"] == 10
    assert sorted(round(d.rangeM) for d in makeDetector(minRangeM=0.1, maxRangeM=200.0).detect(frame)) == [0, 20, 130]


def testHeightBandIsOffByDefault():
    frame = makeFrame(blob(20.0, 0.0, -1.0, 10), blob(20.0, 3.0, 0.5, 10), blob(20.0, -3.0, 4.0, 10))
    assert len(makeDetector().detect(frame)) == 3
    found = makeDetector(zMinM=-0.5, zMaxM=2.0).detect(frame)
    assert len(found) == 1 and found[0].extra["minM"][1] == pytest.approx(2.9, abs=0.05)
    assert len(makeDetector(zMinM=-0.5).detect(frame)) == 2


def testOneCellGapIsClosedAndWiderGapsAreNot():
    near = makeFrame(blob(20.1, 0.1, 0.0, 6, size=0.1), blob(20.5, 0.1, 0.0, 6, size=0.1, seed=2))
    assert [d.extra["nPoints"] for d in makeDetector().detect(near)] == [12]
    assert len(makeDetector(closeCells=0).detect(near)) == 2
    far = makeFrame(blob(20.1, 0.1, 0.0, 6, size=0.1), blob(20.9, 0.1, 0.0, 6, size=0.1, seed=2))
    assert len(makeDetector().detect(far)) == 2


def testTwoPeopleSideBySideAreTwoDetectionsSortedByPoints():
    found = makeDetector().detect(makeFrame(blob(30.0, 2.0, 0.3, 8), blob(30.0, -2.0, 0.3, 14, seed=5)))
    assert [d.extra["nPoints"] for d in found] == [14, 8]
    assert found[0].azDeg > 0 > found[1].azDeg


def testTimeGoingBackwardsStartsANewWindow():
    detector = makeDetector()
    detector.detect(makeFrame(blob(20.0, 0.0, 0.0, 10), i=5))
    detector.detect(makeFrame(i=2))
    assert detector.info["windowPoints"] == 0
    detector.detect(makeFrame(blob(20.0, 0.0, 0.0, 10), i=3))
    detector.reset()
    detector.detect(makeFrame(i=4))
    assert detector.info["windowPoints"] == 0


def testUnknownShotCountGivesNoReturnFraction():
    detector = makeDetector()
    detector.detect(makeFrame(blob(20.0, 0.0, 0.0, 10), nShots=None))
    assert detector.info["returnFraction"] is None and detector.info["returns"] == 10


def testSurveySamples():
    if not any((SURVEY_DIR / "samples").glob("*_cloud.npy")):
        pytest.skip("survey samples are not on this machine")
    detector = makeDetector()
    banded = makeDetector(zMinM=0.0, zMaxM=1.0)
    found = 0
    for frame in lidarSampleFrames(SURVEY_DIR):
        assert frame.points.dtype == np.float32 and frame.points.shape[1] == 4
        assert frame.nShots is None and frame.nReturns == len(frame.points) > 1000
        assert isinstance(detector.detect(frame), list)
        assert detector.info["windowPoints"] == frame.nReturns and detector.info["groups"] >= 1
        found += len(banded.detect(frame))
    assert found >= 1
