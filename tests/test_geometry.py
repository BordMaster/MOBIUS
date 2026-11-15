import numpy as np
import pytest

from mobius import specs
from mobius.geometry import pixelToBearing, xyzToBearing

W = specs.OAKT_THERMAL_WIDTH
H = specs.OAKT_THERMAL_HEIGHT
HFOV = specs.OAKT_THERMAL_HFOV_DEG
VFOV = specs.OAKT_THERMAL_VFOV_DEG


def thermalBearing(x, y):
    return pixelToBearing(x, y, W, H, HFOV, VFOV)


def testImageCenterIsStraightAhead():
    az, el = thermalBearing(W / 2, H / 2)
    assert az == pytest.approx(0.0, abs=1e-9)
    assert el == pytest.approx(0.0, abs=1e-9)


def testImageEdgesAreHalfTheFov():
    assert thermalBearing(W, H / 2)[0] == pytest.approx(HFOV / 2)
    assert thermalBearing(0, H / 2)[0] == pytest.approx(-HFOV / 2)
    assert thermalBearing(W / 2, 0)[1] == pytest.approx(VFOV / 2)
    assert thermalBearing(W / 2, H)[1] == pytest.approx(-VFOV / 2)


def testRightOfCenterIsPositiveAz():
    assert thermalBearing(W / 2 + 10, H / 2)[0] > 0
    assert thermalBearing(W / 2 - 10, H / 2)[0] < 0


def testAboveCenterIsPositiveEl():
    assert thermalBearing(W / 2, H / 2 - 10)[1] > 0
    assert thermalBearing(W / 2, H / 2 + 10)[1] < 0


def testPinholeNotLinear():
    az, _ = thermalBearing(W * 0.75, H / 2)
    expected = np.degrees(np.arctan(0.5 * np.tan(np.radians(HFOV / 2))))
    assert az == pytest.approx(expected)
    assert az > HFOV / 4


def testLivoxStraightAhead():
    az, el, rng = xyzToBearing(10.0, 0.0, 0.0)
    assert az == pytest.approx(0.0, abs=1e-9)
    assert el == pytest.approx(0.0, abs=1e-9)
    assert rng == pytest.approx(10.0)


def testLivoxLeftSideIsNegativeAz():
    assert xyzToBearing(10.0, 2.0, 0.0)[0] < 0
    assert xyzToBearing(10.0, -2.0, 0.0)[0] > 0
    assert xyzToBearing(10.0, 10.0, 0.0)[0] == pytest.approx(-45.0)


def testLivoxUpIsPositiveEl():
    assert xyzToBearing(10.0, 0.0, 1.0)[1] > 0
    assert xyzToBearing(10.0, 0.0, -1.0)[1] < 0
    assert xyzToBearing(10.0, 0.0, 10.0)[1] == pytest.approx(45.0)


def testLivoxRange():
    assert xyzToBearing(3.0, 4.0, 12.0)[2] == pytest.approx(13.0)


def testCameraAndLidarAgreeOnTheSameRay():
    fx = (W / 2) / np.tan(np.radians(HFOV / 2))
    fy = (H / 2) / np.tan(np.radians(VFOV / 2))
    for x, y, z in [(50.0, 0.0, 0.0), (50.0, -12.0, 3.0), (20.0, 9.0, -6.0), (5.0, 3.0, 2.0)]:
        px = W / 2 + fx * (-y / x)
        py = H / 2 - fy * (z / x)
        camAz, camEl = thermalBearing(px, py)
        lidarAz, lidarEl, _ = xyzToBearing(x, y, z)
        assert camAz == pytest.approx(lidarAz)
        assert camEl == pytest.approx(lidarEl)


def testArraysWork():
    az, el = thermalBearing(np.array([0.0, W / 2, W]), np.array([H / 2, H / 2, H / 2]))
    assert az == pytest.approx([-HFOV / 2, 0.0, HFOV / 2], abs=1e-9)
    assert el == pytest.approx([0.0, 0.0, 0.0], abs=1e-9)
    cloud = np.array([[10.0, 0.0, 0.0], [10.0, 10.0, 0.0], [0.0, 0.0, 0.0]])
    az, el, rng = xyzToBearing(cloud[:, 0], cloud[:, 1], cloud[:, 2])
    assert az == pytest.approx([0.0, -45.0, 0.0], abs=1e-9)
    assert rng == pytest.approx([10.0, np.sqrt(200.0), 0.0])
