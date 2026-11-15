import json

import numpy as np
import pytest

from mobius.detection import FIELDS, Detection


def makeDetection():
    return Detection("mid40", 1234.5, -3.2, 0.4, 1.1, 2.0, 0.87, rangeM=48.6, trackId=7,
                     extra={"points": 14, "meanRefl": 31.5})


def testRoundTrip():
    det = makeDetection()
    d = det.toDict()
    assert tuple(d) == FIELDS
    back = Detection.fromDict(d)
    assert back == det
    assert back.toDict() == d


def testRoundTripAsJsonLine():
    det = makeDetection()
    line = json.dumps(det.toDict())
    assert "\n" not in line
    assert Detection.fromDict(json.loads(line)) == det


def testNoneFieldsSurvive():
    det = Detection("oakt", 10.0, 5.0, -1.0, 0.8, 1.6, 0.6)
    assert det.rangeM is None
    assert det.trackId is None
    assert det.extra == {}
    back = Detection.fromDict(json.loads(json.dumps(det.toDict())))
    assert back.rangeM is None
    assert back.trackId is None
    assert back == det


def testNumpyValuesBecomeJsonSafe():
    det = Detection("oak4", np.float64(2.0), np.float32(1.5), np.float32(-0.5), np.float32(3.0),
                    np.float32(6.0), np.float32(0.9), rangeM=np.float32(4.25))
    back = Detection.fromDict(json.loads(json.dumps(det.toDict())))
    assert back == det
    assert back.rangeM == pytest.approx(4.25)


def testToDictCopiesExtra():
    det = makeDetection()
    det.toDict()["extra"]["points"] = 0
    assert det.extra["points"] == 14


def testUnknownSensorIsRejected():
    with pytest.raises(ValueError):
        Detection("radar", 0.0, 0.0, 0.0, 1.0, 1.0, 0.5)
