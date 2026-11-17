import numpy as np
import pytest

from mobius import specs
from mobius.config import loadConfig
from mobius.detectors.stereo import StereoDetector, colorBox, imageTangents
from mobius.geometry import pixelToBearing
from mobius.sources.frame import Oak4Frame

SETTINGS = loadConfig(localPath=None)["stereo"]
COLOR = np.zeros((specs.OAK4_COLOR_HEIGHT, specs.OAK4_COLOR_WIDTH, 3), np.uint8)
WIDE = (512, 288)
TALL = (512, 384)


def person(box, confidence=0.8, label="person"):
    return {"label": label, "confidence": confidence, "box": box}


def makeFrame(detections, depth=None, nnSize=WIDE, tHost=50.0):
    return Oak4Frame(7, tHost, 1.0, COLOR, depth, detections, nnSize)


# where a color pixel should land in the depth image, written out again from the numbers in specs.py
def depthPixel(xColor, yColor):
    return (specs.OAK4_DEPTH_CX_PX + specs.OAK4_DEPTH_PER_COLOR_PX * (xColor - 960),
            specs.OAK4_DEPTH_CY_PX + specs.OAK4_DEPTH_PER_COLOR_PX * (yColor - 540))


def depthWithPatch(colorBoxPx, mm, background=0):
    depth = np.full((specs.OAK4_MONO_HEIGHT, specs.OAK4_MONO_WIDTH), background, np.uint16)
    x1, y1 = depthPixel(colorBoxPx[0], colorBoxPx[1])
    x2, y2 = depthPixel(colorBoxPx[2], colorBoxPx[3])
    depth[int(y1):int(y2) + 1, int(x1):int(x2) + 1] = mm
    return depth


def testImageFieldsOfView():
    for size in (WIDE, (1920, 1080)):
        tanH, tanV = imageTangents(size)
        assert 2 * np.degrees(np.arctan(tanH)) == pytest.approx(specs.OAK4_COLOR_HFOV_DEG)
        assert 2 * np.degrees(np.arctan(tanV)) == pytest.approx(specs.OAK4_COLOR_VFOV_DEG, abs=0.01)
    tanH, tanV = imageTangents(TALL)
    assert 2 * np.degrees(np.arctan(tanH)) == pytest.approx(specs.OAK4_COLOR_HFOV_DEG)
    assert 2 * np.degrees(np.arctan(tanV)) == pytest.approx(specs.OAK4_COLOR_SENSOR_VFOV_DEG, abs=0.05)
    tanH, tanV = imageTangents((384, 512))
    assert tanV == pytest.approx(np.tan(np.radians(specs.OAK4_COLOR_SENSOR_VFOV_DEG / 2))) and tanH == pytest.approx(tanV * 0.75)


def testBoxInTheMiddleIsStraightAhead():
    for nnSize in (WIDE, TALL, None):
        det = StereoDetector(SETTINGS).detect(makeFrame([person([0.45, 0.4, 0.55, 0.6])], nnSize=nnSize))[0]
        assert det.sensor == "oak4" and det.tHost == 50.0 and det.score == 0.8
        assert det.azDeg == pytest.approx(0.0, abs=1e-9) and det.elDeg == pytest.approx(0.0, abs=1e-9)
        assert det.rangeM is None and det.trackId is None
    wide = StereoDetector(SETTINGS).detect(makeFrame([person([0.45, 0.4, 0.55, 0.6])], nnSize=WIDE))[0]
    tall = StereoDetector(SETTINGS).detect(makeFrame([person([0.45, 0.4, 0.55, 0.6])], nnSize=TALL))[0]
    assert wide.widthDeg == pytest.approx(tall.widthDeg) and wide.widthDeg == pytest.approx(7.64, abs=0.01)
    assert tall.heightDeg == pytest.approx(wide.heightDeg * 4 / 3, rel=0.01)
    assert wide.extra["boxPx"] == [864, 432, 192, 216] and tall.extra["boxPx"] == [864, 396, 192, 288]


def testBearingMatchesThePixelBearingOfTheColorImage():
    box = [0.70, 0.20, 0.80, 0.50]
    for nnSize in (WIDE, TALL):
        det = StereoDetector(SETTINGS).detect(makeFrame([person(box)], nnSize=nnSize))[0]
        x1, y1, x2, y2 = colorBox(box, nnSize, specs.OAK4_COLOR_WIDTH, specs.OAK4_COLOR_HEIGHT)
        az, el = pixelToBearing((x1 + x2) / 2, (y1 + y2) / 2, specs.OAK4_COLOR_WIDTH, specs.OAK4_COLOR_HEIGHT,
                                specs.OAK4_COLOR_HFOV_DEG, specs.OAK4_COLOR_VFOV_DEG)
        assert det.azDeg == pytest.approx(az, abs=0.01) and det.elDeg == pytest.approx(el, abs=0.01)
        assert det.azDeg > 0 and det.elDeg > 0
    # the same box means a higher target when the network's image is the taller one
    wide = StereoDetector(SETTINGS).detect(makeFrame([person(box)], nnSize=WIDE))[0]
    tall = StereoDetector(SETTINGS).detect(makeFrame([person(box)], nnSize=TALL))[0]
    assert tall.elDeg > wide.elDeg and tall.azDeg == pytest.approx(wide.azDeg)
    assert wide.extra["boxPx"] == [1344, 216, 192, 324]
    # the top of the taller image is above what the 1080p color image shows
    assert colorBox([0, 0, 1, 1], TALL, 1920, 1080) == pytest.approx([0, -180, 1920, 1260])
    assert colorBox([0, 0, 1, 1], WIDE, 1920, 1080) == pytest.approx([0, 0, 1920, 1080])


def testRangeIsTheMedianDepthInTheMiddleOfTheBox():
    box = [0.45, 0.3, 0.55, 0.7]
    px = colorBox(box, WIDE, 1920, 1080)
    cx, cy, w, h = (px[0] + px[2]) / 2, (px[1] + px[3]) / 2, px[2] - px[0], px[3] - px[1]
    middle = [cx - 0.15 * w, cy - 0.15 * h, cx + 0.15 * w, cy + 0.15 * h]
    # 7 m in the middle 30 percent, a 3 m wall everywhere else: the wall must not count
    depth = depthWithPatch(middle, 7000, background=3000)
    detector = StereoDetector(SETTINGS)
    det = detector.detect(makeFrame([person(box)], depth))[0]
    assert det.extra["depthM"] == 7.0 and det.rangeM == pytest.approx(7.0, abs=0.01)
    assert det.extra["depthPx"] > 500 and det.extra["depthAgeS"] == 0.0
    assert detector.info == {"camera": 1, "people": 1, "kept": 1, "withRange": 1, "depthAgeS": 0.0}
    # the median ignores a few wrong pixels
    depth[int(depthPixel(cx, cy)[1]), :] = 19000
    assert StereoDetector(SETTINGS).detect(makeFrame([person(box)], depth))[0].extra["depthM"] == 7.0


def testRangeOffAxisIsLongerThanTheDepth():
    box = [0.85, 0.1, 0.95, 0.3]
    depth = np.full((specs.OAK4_MONO_HEIGHT, specs.OAK4_MONO_WIDTH), 10000, np.uint16)
    det = StereoDetector(SETTINGS).detect(makeFrame([person(box)], depth))[0]
    az, el = np.radians(det.azDeg), np.radians(det.elDeg)
    assert det.extra["depthM"] == 10.0
    assert det.rangeM == pytest.approx(10.0 / (np.cos(az) * np.cos(el)), rel=1e-6) and det.rangeM > 11.5


def testDepthOutsideTheValidBandGivesNoRange():
    box = [0.45, 0.3, 0.55, 0.7]
    for mm in (0, 150, 20001, 65535):
        depth = np.full((specs.OAK4_MONO_HEIGHT, specs.OAK4_MONO_WIDTH), mm, np.uint16)
        detector = StereoDetector(SETTINGS)
        det = detector.detect(makeFrame([person(box)], depth))[0]
        assert det.rangeM is None and det.extra["depthM"] is None and det.extra["depthPx"] == 0
        assert detector.info["withRange"] == 0 and detector.info["kept"] == 1
    for mm in (200, 20000):
        depth = np.full((specs.OAK4_MONO_HEIGHT, specs.OAK4_MONO_WIDTH), mm, np.uint16)
        assert StereoDetector(SETTINGS).detect(makeFrame([person(box)], depth))[0].extra["depthM"] == mm / 1000


def testConfidenceAndLabelFilter():
    detections = [person([0.1, 0.4, 0.2, 0.6], 0.34), person([0.3, 0.4, 0.4, 0.6], 0.35),
                  person([0.5, 0.4, 0.6, 0.6], 0.9), person([0.7, 0.4, 0.8, 0.6], 0.95, "boat")]
    detector = StereoDetector(SETTINGS)
    out = detector.detect(makeFrame(detections))
    assert [d.score for d in out] == [0.9, 0.35] and all(d.extra["label"] == "person" for d in out)
    assert detector.info == {"camera": 4, "people": 3, "kept": 2, "withRange": 0, "depthAgeS": None}
    both = StereoDetector({**SETTINGS, "labels": ["person", "boat"], "minConfidence": 0.1})
    assert [d.extra["label"] for d in both.detect(makeFrame(detections))] == ["boat", "person", "person", "person"]


def testNoNetworkResultGivesNothing():
    detector = StereoDetector(SETTINGS)
    assert detector.detect(makeFrame(None)) == [] and detector.info["camera"] is None
    assert detector.detect(makeFrame([])) == [] and detector.info["camera"] == 0


def testLastDepthIsUsedForFramesWithoutOne():
    box = [0.45, 0.3, 0.55, 0.7]
    depth = np.full((specs.OAK4_MONO_HEIGHT, specs.OAK4_MONO_WIDTH), 5000, np.uint16)
    detector = StereoDetector(SETTINGS)
    assert detector.detect(makeFrame([person(box)], depth, tHost=10.0))[0].rangeM == pytest.approx(5.0, abs=0.01)
    held = detector.detect(makeFrame([person(box)], None, tHost=10.1))[0]
    assert held.rangeM == pytest.approx(5.0, abs=0.01) and held.extra["depthAgeS"] == 0.1
    assert detector.info["depthAgeS"] == 0.1
    old = detector.detect(makeFrame([person(box)], None, tHost=10.0 + SETTINGS["maxDepthAgeS"] + 0.05))[0]
    assert old.rangeM is None and old.extra["depthAgeS"] is None and detector.info["depthAgeS"] is None
    # a replay that jumps back must not use depth from its future
    detector.detect(makeFrame([person(box)], depth, tHost=20.0))
    assert detector.detect(makeFrame([person(box)], None, tHost=5.0))[0].rangeM is None
    detector.detect(makeFrame([person(box)], depth, tHost=5.1))
    detector.reset()
    assert detector.detect(makeFrame([person(box)], None, tHost=5.15))[0].rangeM is None


def testBoxesAtAndPastTheEdges():
    depth = np.full((specs.OAK4_MONO_HEIGHT, specs.OAK4_MONO_WIDTH), 4000, np.uint16)
    for box in ([0.0, 0.0, 0.05, 0.1], [0.95, 0.9, 1.0, 1.0], [0.0, 0.0, 1.0, 1.0], [0.4, 0.0, 0.6, 0.02]):
        for nnSize in (WIDE, TALL):
            det = StereoDetector(SETTINGS).detect(makeFrame([person(box)], depth, nnSize=nnSize))[0]
            assert det.extra["depthM"] == 4.0
    # a one-pixel person still gets a depth
    det = StereoDetector(SETTINGS).detect(makeFrame([person([0.5, 0.5, 0.501, 0.502])], depth))[0]
    assert det.extra["depthPx"] >= 1 and det.extra["depthM"] == 4.0
    # smaller depth images are scaled, not indexed out of range
    small = np.full((400, 640), 4000, np.uint16)
    assert StereoDetector(SETTINGS).detect(makeFrame([person([0.9, 0.9, 1.0, 1.0])], small))[0].extra["depthM"] == 4.0


def testDepthMappingAgainstTheSurveyFit():
    # the middle of the color image lands left of and above the middle of the depth image
    x, y = depthPixel(960, 540)
    assert (x, y) == (specs.OAK4_DEPTH_CX_PX, specs.OAK4_DEPTH_CY_PX) and 600 < x < 640 and 380 < y < 400
    # and the whole color image fits inside the depth image, which sees wider
    for corner in ((0, 0), (1920, 1080)):
        x, y = depthPixel(*corner)
        assert 0 <= x <= specs.OAK4_MONO_WIDTH and 0 <= y <= specs.OAK4_MONO_HEIGHT
